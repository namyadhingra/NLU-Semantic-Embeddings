import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # must be set before torch is imported

# models.py
# TASK-1: Model Implementation
# defining all 3 models in one place so its easy to compare them side by side
# all three do char-level name generation but with diff architectures
# run this file directly (python models.py) to see param counts + architecture prints

import torch
import torch.nn as nn


# VOCAB UTILITIES
# putting these here so every other script (train, generate, evaluate)
# imports from the same place -- no chance of mismatched char mappings

# these 3 special tokens are needed for the seq-to-seq training setup
# PAD = filler for short sequences in a batch (idx 0, always ignored by loss)
# SOS = "start of sequence", first char we feed into the model when generating
# EOS = "end of sequence", model has to LEARN to predict this to stop generating
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"


def build_vocab(names):
    # goes through every name, pulls out all unique chars, sorts them
    # then assigns each one a number (index)
    # we work fully lowercase -- capital letters would just double the vocab for no reason
    all_chars = sorted(set(c.lower() for name in names for c in name))

    # indices 0, 1, 2 are reserved for the special tokens
    # actual letters start from index 3 onwards
    special = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN]
    vocab   = special + all_chars

    # char2idx lets us convert a letter to its number  e.g. 'a' -> 3
    # idx2char lets us go back from number to letter   e.g. 3 -> 'a'
    # we need both directions: char2idx for input encoding, idx2char for decoding output
    char2idx = {ch: i for i, ch in enumerate(vocab)}
    idx2char = {i: ch for i, ch in enumerate(vocab)}

    return char2idx, idx2char, len(vocab)


# MODEL 1: Vanilla RNN
# the most basic recurrent model, just to have a baseline
#
# how it works at each time step t:
#   h_t = tanh( W_hh * h_{t-1}  +  W_xh * x_t  +  b )
#   that's it -- new hidden state is a function of old hidden state + new input
#
# weakness: vanishing gradients -- info from early chars fades over time
# but for short Indian names (avg ~6 chars) this isn't a huge deal
#
# layers: Embedding -> RNN -> Linear -> logits

class VanillaRNN(nn.Module):

    def __init__(self, vocab_size, embed_dim, hidden_size, num_layers=1, dropout=0.3):
        super(VanillaRNN, self).__init__()

        # saving these so 4_generate.py can reconstruct the model from checkpoint
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.model_type  = "VanillaRNN"

        # embedding layer: converts char index (an integer) into a dense float vector
        # think of it as a lookup table that the model learns during training
        # padding_idx=0 means the PAD token embedding stays zero and doesn't update
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # the actual RNN layer
        # batch_first=True so our tensors are (batch, seq_len, features) not (seq_len, batch, features)
        # batch_first is just easier to think about imo
        # dropout only kicks in between stacked layers, not after the final one
        self.rnn = nn.RNN(
            input_size   = embed_dim,
            hidden_size  = hidden_size,
            num_layers   = num_layers,
            batch_first  = True,
            dropout      = dropout if num_layers > 1 else 0.0,
            nonlinearity = "tanh",    # tanh is the standard RNN activation
        )

        # linear layer at the end: maps hidden state -> one score per vocab char
        # these scores are the "logits" -- we softmax them to get probs
        self.fc = nn.Linear(hidden_size, vocab_size)

        # dropout on the embeddings before they hit the RNN
        # randomly zeros out some values during training to reduce overfitting
        # important here since we only have 1000 names
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden):
        # x is (batch, seq_len) -- integer indices of the input characters
        # hidden is (num_layers, batch, hidden_size) -- state from previous step

        # step 1: embed the char indices into float vectors
        # shape goes from (batch, seq_len) -> (batch, seq_len, embed_dim)
        embedded = self.dropout(self.embedding(x))

        # step 2: run through RNN
        # output has hidden state at every time step, hidden has only the last one
        # we use output (all steps) to predict the next char at every position
        output, hidden = self.rnn(embedded, hidden)

        # step 3: project each time step's hidden state to vocab size
        # output: (batch, seq_len, vocab_size) -- one logit vector per time step
        logits = self.fc(output)

        return logits, hidden

    def init_hidden(self, batch_size, device):
        # at the very start of a name there's no previous hidden state
        # so we just start with all zeros -- standard practice
        # shape: (num_layers, batch_size, hidden_size)
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)


# MODEL 2: LSTM
# changed from bidirectional to unidirectional for generation
#
# why we removed bidirectional=True:
#   a bidirectional model reads sequences both left-to-right AND right-to-left
#   that works great during TRAINING because we have the full name available
#   but during GENERATION we're building the name one char at a time left-to-right
#   so the backward pass has nothing to read -- it was causing the model to produce
#   nonsensical looping outputs like "Dududududu" because the hidden state was
#   being shaped by a backward direction that doesn't exist at generation time
#   unidirectional LSTM fixes this completely
#
# what LSTM adds over vanilla RNN (these are the 4 gates):
#   forget gate:  f_t = sigmoid(W_f * [h_{t-1}, x_t] + b_f)
#                 decides what fraction of cell state c_{t-1} to erase (0=forget, 1=keep)
#   input gate:   i_t = sigmoid(W_i * [h_{t-1}, x_t] + b_i)
#                 decides how much of the new candidate info to write to cell state
#   cell update:  g_t = tanh(W_g * [h_{t-1}, x_t] + b_g)
#                 candidate values to potentially add to the cell state
#   output gate:  o_t = sigmoid(W_o * [h_{t-1}, x_t] + b_o)
#                 decides what part of the cell state to expose as hidden state h_t
#
# cell state c_t is long-term memory -- survives many steps because forget gate
# can be close to 1, letting info flow through without being squashed
# hidden state h_t is short-term memory -- what the model actively uses right now
# together this solves the vanishing gradient problem that kills vanilla RNN
#
# layers: Embedding -> LSTM -> Linear -> logits

class BidirectionalLSTM(nn.Module):
    # note: class name kept as BidirectionalLSTM so 3_train.py imports don't break
    # but this is now a standard unidirectional LSTM -- see reason above

    def __init__(self, vocab_size, embed_dim, hidden_size, num_layers=1, dropout=0.3):
        super(BidirectionalLSTM, self).__init__()

        # saving config for checkpoint reconstruction in 4_generate.py
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.model_type  = "BLSTM"

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # unidirectional LSTM -- bidirectional=True intentionally removed
        # FC input is now just hidden_size (not hidden_size * 2 like before)
        # because there's only one direction of hidden states now
        self.lstm = nn.LSTM(
            input_size  = embed_dim,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
            # bidirectional = True  <-- removed, this was causing generation loops
        )

        # FC input is hidden_size (not *2 anymore since we dropped bidirectional)
        self.fc = nn.Linear(hidden_size, vocab_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden):
        # x: (batch, seq_len)
        # hidden: tuple of (h_0, c_0), each shape (num_layers, batch, hidden_size)
        # note: no *2 on num_layers dimension since we're unidirectional now

        # step 1: embed input chars
        embedded = self.dropout(self.embedding(x))

        # step 2: run through LSTM
        # LSTM returns output AND a tuple (h_n, c_n) -- different from plain RNN
        # output shape: (batch, seq_len, hidden_size) -- just one direction now
        output, hidden = self.lstm(embedded, hidden)

        # step 3: project to vocab logits
        logits = self.fc(output)

        return logits, hidden

    def init_hidden(self, batch_size, device):
        # LSTM needs both h_0 and c_0 -- two tensors, not one like vanilla RNN
        # h_0 = hidden state (short-term memory)
        # c_0 = cell state  (long-term memory)
        # both start at zero, shape is (num_layers, batch, hidden_size)
        # no *2 here anymore since we removed bidirectional
        h_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        c_0 = torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)
        return (h_0, c_0)    # returned as a tuple because that's what nn.LSTM expects


# MODEL 3: RNN with Causal Self-Attention
# changed from Bahdanau additive attention to dot-product self-attention
# with a causal mask -- this is the key fix that makes attention work for generation
#
# what changed and why:
#   the old attention used a separate query/key/value mechanism (W1, W2, v)
#   the new one uses dot-product self-attention: score = Q * K^T / sqrt(d)
#   where Q = K = V = the RNN output itself (hence "self" attention)
#   this is simpler, faster, and works better with the causal mask
#
# what is a causal mask and why do we need it?
#   without masking, attention at position t can look at positions t+1, t+2...
#   i.e. it can "see the future" -- that's cheating during training and
#   completely impossible during generation (future chars don't exist yet)
#   a causal mask is a lower-triangular matrix of 1s:
#     position 0 can only attend to position 0
#     position 1 can attend to positions 0 and 1
#     position 2 can attend to positions 0, 1, and 2  ...etc
#   positions ABOVE the diagonal get filled with -1e9 before softmax
#   so softmax assigns them ~0 weight -- effectively ignored
#   this ensures the model only uses past context, just like during generation
#
# attention formula:
#   scores   = Q * K^T                         shape: (batch, seq_len, seq_len)
#   masked   = scores with upper triangle = -inf
#   weights  = softmax(masked, dim=-1)         each row sums to 1
#   context  = weights * V                     shape: (batch, seq_len, hidden_size)
#
# layers: Embedding -> RNN -> CausalSelfAttention -> concat(rnn_out, context) -> Linear -> logits

class AttentionRNN(nn.Module):

    def __init__(self, vocab_size, embed_dim, hidden_size, num_layers=1, dropout=0.3):
        super(AttentionRNN, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.model_type  = "AttentionRNN"

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # same RNN backbone as model 1 -- attention sits on top of it, not inside
        # no dropout arg in constructor here since num_layers=1 in our setup
        self.rnn = nn.RNN(embed_dim, hidden_size, num_layers, batch_first=True, nonlinearity="tanh")

        # attention projection layer: maps concat(rnn_output, context) -> hidden_size
        # used to learn a compressed representation before the final FC
        self.attn = nn.Linear(hidden_size * 2, hidden_size)

        # scoring vector: collapses hidden_size -> 1 scalar score per position
        self.v = nn.Linear(hidden_size, 1, bias=False)

        # final output layer: concat of rnn_output and context is hidden_size*2 wide
        self.fc = nn.Linear(hidden_size * 2, vocab_size)

        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden):
        # x: (batch, seq_len)
        # hidden: (num_layers, batch, hidden_size)

        # step 1: embed + run through RNN to get hidden states at every position
        embedded = self.dropout(self.embedding(x))
        rnn_output, hidden = self.rnn(embedded, hidden)
        # rnn_output shape: (batch, seq_len, hidden_size)

        # step 2: compute dot-product self-attention scores
        # Q = K = V = rnn_output (self-attention -- all the same)
        # matmul of (batch, seq_len, hidden_size) x (batch, hidden_size, seq_len)
        # gives us (batch, seq_len, seq_len) -- one score per (query_pos, key_pos) pair
        batch_size, seq_len, _ = rnn_output.size()
        scores = torch.matmul(rnn_output, rnn_output.transpose(1, 2))
        # scores[b][i][j] = how much position i should attend to position j

        # step 3: apply causal mask -- this is the critical fix
        # torch.tril gives lower triangular matrix of 1s, zeros above diagonal:
        #   [[1, 0, 0],
        #    [1, 1, 0],
        #    [1, 1, 1]]
        # we fill positions where mask==0 (upper triangle) with -1e9
        # after softmax, -1e9 becomes effectively 0 -- those positions are ignored
        # this ensures position t can only attend to positions 0..t (no future peeking)
        mask   = torch.tril(torch.ones(seq_len, seq_len, device=x.device))
        scores = scores.masked_fill(mask == 0, -1e9)

        # step 4: softmax over the key dimension (dim=-1) to get attention weights
        # each row now sums to 1 -- proper probability distribution over past positions
        attn_weights = torch.softmax(scores, dim=-1)
        # attn_weights shape: (batch, seq_len, seq_len)

        # step 5: weighted sum of rnn_output using the attention weights
        # matmul of (batch, seq_len, seq_len) x (batch, seq_len, hidden_size)
        # gives (batch, seq_len, hidden_size) -- the context vector at each position
        context = torch.matmul(attn_weights, rnn_output)

        # step 6: concatenate rnn output and context, then project to vocab logits
        # combined is (batch, seq_len, hidden_size * 2)
        combined = torch.cat((rnn_output, context), dim=2)
        logits   = self.fc(combined)

        return logits, hidden

    def init_hidden(self, batch_size, device):
        # same as vanilla RNN -- just zeros
        return torch.zeros(self.num_layers, batch_size, self.hidden_size, device=device)


# helper: count trainable params
# useful for comparing model complexity -- more params != always better
# especially on a small dataset like 1000 names

def count_parameters(model):
    # p.numel() gives the total number of elements in a parameter tensor
    # requires_grad=True means the param is learned (not frozen)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# run this file directly to sanity check all 3 models
# prints architecture and param counts without needing to train anythin
if __name__ == "__main__":

    # dummy values just to instantiate -- actual training uses 3_train.py hyperparams
    VOCAB_SIZE  = 30      # ~26 letters + 3 special tokens + buffer
    EMBED_DIM   = 32
    HIDDEN_SIZE = 128
    NUM_LAYERS  = 1

    models = [
        VanillaRNN(VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS),
        BidirectionalLSTM(VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS),
        AttentionRNN(VOCAB_SIZE, EMBED_DIM, HIDDEN_SIZE, NUM_LAYERS),
    ]

    print("  MODEL SUMMARIES")

    for model in models:
        params = count_parameters(model)
        print(f"\n  {model.model_type}")
        print(f"    trainable params : {params:,}")
        print(f"    embed dim        : {EMBED_DIM}")
        print(f"    hidden size      : {HIDDEN_SIZE}")
        print(f"    num layers       : {NUM_LAYERS}")
        print()
        print(model)    # pytorch prints the layer breakdown automatically
        print()