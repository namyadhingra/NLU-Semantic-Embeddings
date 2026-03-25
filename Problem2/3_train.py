import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # must be set before torch is imported

# 3_train.py
# TASK-1 (continued): Training
# trains all 3 models on TrainingNames.txt using the exact same setup
# so the comparison between them is fair -- no model gets an advantage
#
# how char-level training works:
#   input  sequence:  <SOS> p r i y a
#   target sequence:        p r i y a <EOS>
#   at each step, model sees one char and must predict the NEXT one
#   this offset-by-one setup is called "teacher forcing"
#   loss is cross-entropy averaged over all char positions in the batch

import time
import json
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from models import (
    VanillaRNN, BidirectionalLSTM, AttentionRNN,
    build_vocab, count_parameters,
    SOS_TOKEN, EOS_TOKEN, PAD_TOKEN
)

os.makedirs("models",  exist_ok=True)
os.makedirs("reports", exist_ok=True)


# -----------------------------------------------------------------------
# HYPERPARAMETERS
# all 3 models use these exact same values -- important for fair comparison
#
# why these specific values after tuning:
#   HIDDEN_SIZE 64 (was 256): 256 was too big for 1000 names, BLSTM overfit badly
#   and started looping (Dududududu...) -- smaller hidden size forces it to generalise
#
#   EPOCHS 150 (was 80): more passes helps all models converge properly,
#   especially AttentionRNN which needs longer to learn the attention weights
#
#   LEARNING_RATE 0.001 (was 0.003): slower lr = more stable training,
#   less chance of overshooting and getting stuck in a bad local minimum
#
#   DROPOUT 0.4 (was 0.3): bumped up slightly since BLSTM was clearly overfitting
#
#   BATCH_SIZE 32 (was 64): smaller batches = noisier gradients = better generalisation
#   on small datasets, this is usually a good thing
# -----------------------------------------------------------------------

EMBED_DIM     = 32      # how many floats represent each character -- 32 is plenty for ~27 chars
HIDDEN_SIZE   = 64      # reduced from 256 -- 256 was too expressive for only 1000 names
NUM_LAYERS    = 1       # stacking layers helps but needs way more data, 1 is fine here
LEARNING_RATE = 0.001   # reduced from 0.003 -- slower but more stable convergence
BATCH_SIZE    = 32      # reduced from 64 -- smaller batches generalise better on small data
EPOCHS        = 150     # increased from 80 -- models need more time to properly converge
DROPOUT       = 0.4     # increased from 0.3 -- more regularisation to combat overfitting
CLIP          = 1.0     # reduced from 5.0 -- tighter clipping keeps training more stable
DATASET_PATH  = "TrainingNames.txt"


# -----------------------------------------------------------------------
# DATASET CLASS
# pytorch needs data wrapped in a Dataset so DataLoader can batch it
# this class handles converting a name string into (input, target) tensors
# -----------------------------------------------------------------------

class NamesDataset(Dataset):

    def __init__(self, names, char2idx):
        self.names    = names
        self.char2idx = char2idx

    def __len__(self):
        # DataLoader calls this to know how many samples exist
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx].lower()    # lowercase since our vocab is all lowercase

        # convert each char in the name to its integer index
        # skip chars not in vocab (shouldn't happen after 1_dataset.py cleanup)
        char_indices = [self.char2idx[c] for c in name if c in self.char2idx]

        # input  = [SOS, c1, c2, c3, ..., cn]
        # target = [c1, c2, c3, ..., cn, EOS]
        # so at position t, input[t] is the current char and target[t] is what to predict
        # this is the standard language model training setup
        input_seq  = [self.char2idx[SOS_TOKEN]] + char_indices
        target_seq = char_indices + [self.char2idx[EOS_TOKEN]]

        return (
            torch.tensor(input_seq,  dtype=torch.long),
            torch.tensor(target_seq, dtype=torch.long),
        )


def collate_fn(batch):
    # problem: names have diff lengths so tensors in a batch have diff sizes
    # pytorch can't stack diff-sized tensors directly -- they need to be the same shape
    # solution: pad shorter seqs with 0 (our PAD index) up to the length of the longest one
    inputs, targets = zip(*batch)    # unzip list of (input, target) pairs into two tuples

    # pad_sequence handles the padding automatically, batch_first=True keeps (batch, seq_len) shape
    inputs_padded  = nn.utils.rnn.pad_sequence(inputs,  batch_first=True, padding_value=0)
    targets_padded = nn.utils.rnn.pad_sequence(targets, batch_first=True, padding_value=0)

    return inputs_padded, targets_padded


# -----------------------------------------------------------------------
# TRAINING LOOP
# same function used for all 3 models -- only the model object changes
# -----------------------------------------------------------------------

def train_model(model, dataloader, optimizer, scheduler, criterion, device, epochs, clip, model_name):

    model.train()    # tells pytorch to enable dropout (disabled during eval/generation)
    loss_history = []

    print(f"\n  training: {model_name}  |  params: {count_parameters(model):,}")
    print(f"  " + "-" * 50)

    start_time = time.time()

    for epoch in range(1, epochs + 1):

        total_loss = 0.0

        for input_batch, target_batch in dataloader:

            # move both tensors to GPU/CPU -- must match the model's device
            input_batch  = input_batch.to(device)
            target_batch = target_batch.to(device)

            batch_size = input_batch.size(0)

            # fresh hidden state for every batch
            # we do NOT want state from one name bleeding into the next
            hidden = model.init_hidden(batch_size, device)

            # zero out accumulated gradients from the previous iteration
            # if we skip this, gradients pile up and training goes haywire
            optimizer.zero_grad()

            # forward pass -- model processes the whole input seq at once
            logits, _ = model(input_batch, hidden)
            # logits shape: (batch, seq_len, vocab_size)

            # cross entropy expects (N, C) and (N,) so we need to flatten the batch and seq dims
            # view(-1, logits.size(-1)) reshapes (batch, seq_len, vocab_size) -> (batch*seq_len, vocab_size)
            # target_batch.view(-1) reshapes (batch, seq_len) -> (batch*seq_len,)
            loss = criterion(
                logits.view(-1, logits.size(-1)),
                target_batch.view(-1)
            )

            # backward pass: compute gradients for every parameter
            loss.backward()

            # clip gradients before the optimizer step
            # RNNs are notorious for exploding gradients, clip_grad_norm_ scales them down
            # if the total norm exceeds `clip` -- this keeps training stable
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)

            # finally update the parameters using the gradients
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        loss_history.append(avg_loss)

        # step the lr scheduler -- reduces lr when loss stops improving
        # this helps squeeze out more performance in the later epochs
        scheduler.step(avg_loss)

        # print every 10 epochs so we can see if loss is going down
        if epoch % 10 == 0 or epoch == 1:
            elapsed = time.time() - start_time
            current_lr = optimizer.param_groups[0]["lr"]
            print(f"  epoch {epoch:>3}/{epochs}  |  loss: {avg_loss:.4f}  |  lr: {current_lr:.5f}  |  time: {elapsed:.1f}s")

    # save model checkpoint -- we need this in generate.py and evaluate.py
    # saving state_dict + config so we can fully reconstruct the model later
    save_path = os.path.join("models", f"{model_name}.pt")
    torch.save({
        "model_state_dict" : model.state_dict(),    # the actual learned weights
        "model_type"       : model.model_type,      # which class to rebuild with
        "hidden_size"      : model.hidden_size,     # needed to reconstruct architecture
        "num_layers"       : model.num_layers,      # same
        "loss_history"     : loss_history,          # nice to have for plotting
    }, save_path)

    print(f"\n  saved -> {save_path}")
    return loss_history


# -----------------------------------------------------------------------
# MAIN
# loads data, builds vocab, trains all 3 models one after another
# -----------------------------------------------------------------------

def main():

    # load names from the cleaned file (1_dataset.py should have already run)
    if not os.path.exists(DATASET_PATH):
        print(f"cant find {DATASET_PATH} -- run 1_dataset.py first")
        return

    with open(DATASET_PATH, encoding="utf-8") as f:
        names = [line.strip() for line in f if line.strip()]

    print(f"loaded {len(names)} names from {DATASET_PATH}")

    # build char vocab from the training data
    # IMPORTANT: save the vocab to disk right after building it
    # generate.py must use the exact same char->index mapping or outputs will be garbage
    char2idx, idx2char, vocab_size = build_vocab(names)

    with open("models/vocab.json", "w") as f:
        json.dump({"char2idx": char2idx, "idx2char": idx2char}, f, indent=2)

    print(f"vocab size: {vocab_size}")
    print(f"chars: {sorted(k for k in char2idx if len(k) == 1)}\n")

    # wrap names in our Dataset class and hand it to DataLoader
    # shuffle=True so the model doesn't memorise the order of names
    dataset    = NamesDataset(names, char2idx)
    dataloader = DataLoader(
        dataset,
        batch_size = BATCH_SIZE,
        shuffle    = True,
        collate_fn = collate_fn,    # our custom padding function defined above
    )

    # use GPU if available -- training is much faster with CUDA
    # if no GPU, falls back to CPU (will be slower but works fine)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on: {device}\n")

    # CrossEntropyLoss with ignore_index=0 skips PAD positions when computing loss
    # we don't want to penalise the model for what it predicts on padding chars
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    # list of (name, model_instance) -- loop through and train each one
    # all models get the same vocab_size, embed_dim, hidden_size, etc.
    model_configs = [
        ("VanillaRNN",   VanillaRNN(vocab_size,   EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)),
        ("BLSTM",        BidirectionalLSTM(vocab_size, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)),
        ("AttentionRNN", AttentionRNN(vocab_size, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS, DROPOUT)),
    ]

    all_histories = {}

    for model_name, model in model_configs:
        model = model.to(device)    # move model weights to GPU/CPU

        # Adam handles the lr scheduling automatically -- no need for manual lr decay
        # weight_decay adds L2 regularisation to every parameter update
        # this penalises large weights by shrinking them slightly each step
        # formula: effective_grad = grad + weight_decay * param
        # for AttentionRNN specifically, without this the attention weight matrices
        # (attn, v) can grow very large -> softmax gets spiky -> model fixates on
        # one char and repeats it forever ("Uuuuuu", "Aaaaaa" etc.)
        # 1e-5 is a very small penalty -- just enough to keep weights in check
        # without slowing down learning or hurting the other two models
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)

        # ReduceLROnPlateau: if loss doesn't improve for 10 epochs, cut lr by half
        # this helps models that get stuck -- they explore more carefully with a smaller step
        # patience=10 means it waits 10 epochs before deciding loss has plateaued
        # factor=0.5 means lr gets multiplied by 0.5 (halved) each time it triggers
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )

        history = train_model(
            model, dataloader, optimizer, scheduler, criterion,
            device, EPOCHS, CLIP, model_name
        )
        all_histories[model_name] = history

    # quick summary table at the end so we can compare final losses
    print("\n  FINAL TRAINING LOSS")
    print("  " + "-" * 45)
    print(f"  {'model':<20} {'final loss':>12}  {'best loss':>10}")
    print("  " + "-" * 45)
    for name, hist in all_histories.items():
        print(f"  {name:<20} {hist[-1]:>12.4f}  {min(hist):>10.4f}")

    print("\ndone. all models saved to models/")


if __name__ == "__main__":
    main()