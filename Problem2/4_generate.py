import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # must be set before torch is imported

# 4_generate.py
# TASK-2 (part) + TASK-3: Name Generation
# loads the trained model checkpoints and generates 200 names from each one
#
# how generation works (called "autoregressive" decoding):
#   step 1: feed <SOS> as first input with a zeroed hidden state
#   step 2: model outputs scores over the whole vocab (which char comes next?)
#   step 3: sample from those scores using temperature (explained below)
#   step 4: feed the sampled char back in as the new input
#   step 5: repeat until model predicts <EOS> or we hit max length
#
# temperature controls how "creative" the sampling is:
#   temp < 1.0 -> divide logits by small number -> scores get spikier
#                 model picks more confidently -> safer, more common names
#   temp = 1.0 -> unchanged, use raw probs from softmax
#   temp > 1.0 -> divide by large number -> scores flatten out
#                 model less confident -> more random, sometimes weird names
#   we're using 0.8 -- slightly conservative, produces decent Indian names

import json
import torch
import torch.nn.functional as F

from models import (
    VanillaRNN, BidirectionalLSTM, AttentionRNN,
    SOS_TOKEN, EOS_TOKEN, PAD_TOKEN
)

os.makedirs("generated", exist_ok=True)


# -----------------------------------------------------------------------
# SETTINGS
# -----------------------------------------------------------------------

N_NAMES     = 200     # how many names to generate per model
MAX_LENGTH  = 15      # hard cap on name length -- safety net in case EOS never fires
TEMPERATURE = 0.8     # see explanation above
MODELS_DIR  = "models"


# -----------------------------------------------------------------------
# load the vocab that was saved during training
# we MUST use the same char->index mapping -- if we rebuild vocab from scratch
# the indices might be different and the model will output garbage
# -----------------------------------------------------------------------

def load_vocab(models_dir):
    vocab_path = os.path.join(models_dir, "vocab.json")

    if not os.path.exists(vocab_path):
        # vocab.json is created by 3_train.py, so if its missing training hasn't run yet
        raise FileNotFoundError(f"vocab.json not found in {models_dir} -- run 3_train.py first")

    with open(vocab_path) as f:
        vocab_data = json.load(f)

    char2idx = vocab_data["char2idx"]

    # json always saves keys as strings, but we need int keys for idx2char lookups
    # e.g. json gives us {"3": "a"} but we need {3: "a"}
    idx2char = {int(k): v for k, v in vocab_data["idx2char"].items()}

    vocab_size = len(char2idx)
    return char2idx, idx2char, vocab_size


# -----------------------------------------------------------------------
# rebuild a model from a saved .pt checkpoint
# 3_train.py saved the weights + architecture config in the same file
# so we don't need to hardcode which model is which here
# -----------------------------------------------------------------------

def load_model(model_name, vocab_size, embed_dim, device):
    checkpoint_path = os.path.join(MODELS_DIR, f"{model_name}.pt")

    if not os.path.exists(checkpoint_path):
        print(f"  no checkpoint found for {model_name} -- skipping")
        return None

    # map_location lets us load a GPU-trained model onto CPU (and vice versa)
    # without this, loading a cuda checkpoint on a cpu-only machine would crash
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # pull out the config we saved during training
    hidden_size = checkpoint["hidden_size"]
    num_layers  = checkpoint["num_layers"]
    model_type  = checkpoint["model_type"]

    # reconstruct the right architecture based on the saved model_type string
    # dropout=0.0 during generation -- we want deterministic behaviour
    if model_type == "VanillaRNN":
        model = VanillaRNN(vocab_size, embed_dim, hidden_size, num_layers, dropout=0.0)
    elif model_type == "BLSTM":
        model = BidirectionalLSTM(vocab_size, embed_dim, hidden_size, num_layers, dropout=0.0)
    elif model_type == "AttentionRNN":
        model = AttentionRNN(vocab_size, embed_dim, hidden_size, num_layers, dropout=0.0)
    else:
        raise ValueError(f"unknown model type in checkpoint: {model_type}")

    # plug the saved weights back into the model
    model.load_state_dict(checkpoint["model_state_dict"])

    # eval mode: disables dropout so generation is consistent (not random per call)
    model.eval()
    model.to(device)

    return model


# -----------------------------------------------------------------------
# generate ONE name from a model character by character
# this is the core loop -- called hundreds of times in generate_names_for_model
# -----------------------------------------------------------------------

def generate_name(model, char2idx, idx2char, device, temperature=1.0, max_length=15):

    with torch.no_grad():    # no gradient tracking needed during generation -- saves memory

        # start fresh -- new name, new hidden state
        hidden = model.init_hidden(batch_size=1, device=device)

        # the first thing we feed in is always SOS
        # shape needs to be (batch=1, seq_len=1)
        input_char = torch.tensor([[char2idx[SOS_TOKEN]]], dtype=torch.long, device=device)

        generated_chars = []

        for _ in range(max_length):

            # forward pass for a single char at a time
            logits, hidden = model(input_char, hidden)
            # logits: (1, 1, vocab_size) -- batch=1, seq_len=1

            # squeeze out the batch and seq_len dims -> (vocab_size,)
            logits = logits.squeeze(0).squeeze(0)

            # temperature scaling: divide logits before softmax
            # lower temp = spikier distribution = model commits more strongly to likely chars
            logits = logits / temperature

            # softmax converts raw scores to proper probabilities that sum to 1
            probs = F.softmax(logits, dim=-1)

            # sample one char index from the probability distribution
            # multinomial sampling picks randomly according to probs
            # (argmax would always pick the most likely char -- boring and repetitive)
            next_idx = torch.multinomial(probs, num_samples=1).item()

            # if the model sampled EOS, it's done with this name
            if next_idx == char2idx[EOS_TOKEN]:
                break

            # skip PAD or SOS if they appear mid-name (edge case, shouldn't really happen)
            if next_idx in (char2idx[PAD_TOKEN], char2idx[SOS_TOKEN]):
                continue

            char = idx2char[next_idx]

            # repetition loop detection -- catches the "Dududududu" failure mode
            # if the last 3 chars are all the same, the model is stuck in a loop
            # also catches alternating loops like "ababababab" by checking the last 6 chars
            generated_chars.append(char)
            if len(generated_chars) >= 6:
                last6 = generated_chars[-6:]
                # check if it's just 1 or 2 chars repeating over and over
                if len(set(last6)) <= 2:
                    # model is looping -- discard this generation
                    return ""

            # feed this char back in as the next input -- the "autoregressive" part
            input_char = torch.tensor([[next_idx]], dtype=torch.long, device=device)

        # join all chars and capitalise -- "priya" -> "Priya"
        name = "".join(generated_chars).capitalize()
        return name


# -----------------------------------------------------------------------
# generate N valid names from a given model
# loops until we have enough names that pass the basic quality filter
# -----------------------------------------------------------------------

def generate_names_for_model(model, model_name, char2idx, idx2char, device, n=200, temperature=0.8):

    print(f"\n  generating {n} names from {model_name}...")

    generated = []
    attempts  = 0

    # keep going until we collect n valid names
    # we might need more than n attempts because some outputs get filtered out
    while len(generated) < n:
        attempts += 1
        name = generate_name(model, char2idx, idx2char, device, temperature, MAX_LENGTH)

        # basic validity filter:
        # empty string means the loop detector above caught a repetition -- skip it
        # min length 2 to discard single-char garbage
        # must have at least one vowel -- pure consonant strings aren't real names
        if name and len(name) >= 2 and any(v in name.lower() for v in "aeiou"):
            generated.append(name)

        # if we're trying way too many times the model is probably badly trained
        if attempts > n * 20:
            print(f"  warning: only got {len(generated)} valid names after {attempts} attempts -- model might be undertrained")
            break

    # write all generated names to a txt file, one per line
    save_path = os.path.join("generated", f"{model_name}_names.txt")
    with open(save_path, "w", encoding="utf-8") as f:
        for name in generated:
            f.write(name + "\n")

    print(f"  done -- saved {len(generated)} names to {save_path}  ({attempts} attempts total)")
    return generated


# -----------------------------------------------------------------------
# main: load all 3 models and generate names from each
# -----------------------------------------------------------------------

def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"running on: {device}")

    # load the vocab that training saved
    char2idx, idx2char, vocab_size = load_vocab(MODELS_DIR)
    print(f"vocab loaded: {vocab_size} chars\n")

    # embed_dim must match what was used in 3_train.py
    EMBED_DIM = 32

    model_names   = ["VanillaRNN", "BLSTM", "AttentionRNN"]
    all_generated = {}

    for model_name in model_names:
        model = load_model(model_name, vocab_size, EMBED_DIM, device)

        if model is None:
            continue    # no checkpoint found, skip this model

        names = generate_names_for_model(
            model, model_name, char2idx, idx2char, device,
            n=N_NAMES, temperature=TEMPERATURE
        )
        all_generated[model_name] = names

    # print a quick preview so we can eyeball quality before running evaluate.py
    print("\n  PREVIEW (first 15 per model)")
    print("  " + "-" * 50)
    for model_name, names in all_generated.items():
        print(f"\n  {model_name}:")
        print("  " + ",  ".join(names[:15]))

    print("\ndone. check generated/ folder for full lists")


if __name__ == "__main__":
    main()