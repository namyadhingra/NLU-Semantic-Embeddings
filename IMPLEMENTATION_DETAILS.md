# NLU Assignment 2: Technical Implementation Deep-Dive

## Contents
1. Problem 1: Word2Vec Implementation Details
2. Problem 2: RNN Architecture Implementations
3. Training Procedures & Loss Functions
4. Generation Algorithms & Sampling Strategies

---

# Problem 1: Word2Vec Implementation Deep-Dive

## Architecture Comparison: CBOW vs Skip-gram

### CBOW: Many-to-One Architecture

```
INPUT LAYER:           HIDDEN LAYER:         OUTPUT LAYER:
word_{t-m}  ──┐                              ┌─→ P(word_t | context)
word_{t-m+1}─┼───→[Average Embeddings]────→[FC Layer]──┤
    ...      │     (Dimension reduction)   ├─→ softmax ├─→ 30,000 vocab scores
word_{t+m}  ─┘                              └─→ predict P(other words | context)

Forward Pass:
1. Look up embeddings for context words: e_{t-m}, e_{t-m+1}, ..., e_{t+m}  ∈ ℝ^100
2. Average them: h = (1/(2m)) * Σ e_i
3. Project to vocabulary: logits = W_out * h + b  ∈ ℝ^7942
4. Softmax: P(w|context) = exp(logits_w) / Σ_j exp(logits_j)
5. Loss: -log P(w_t | context)
```

**Why CBOW Works**:
- Averaging context words captures "what words tend to appear together"
- Single forward pass per window = computationally efficient
- Loss is supervised: we know the target (center word)

**When CBOW Excels**:
- Large corpora where frequent words appear in similar contexts
- Limited computational resources (1 pass per window)
- Want fast training (skip computation on rare words)

### Skip-gram: One-to-Many Architecture

```
INPUT LAYER:          HIDDEN LAYER:              OUTPUT LAYER:
word_t  ───→[Embed]→[Look up vector]────→[FC Layer]────┬──→ P(word_{t-m} | word_t)
                      v_t ∈ ℝ^100                       ├──→ P(word_{t-m+1} | word_t)
                                                        ├──→ ...
                                                        └──→ P(word_{t+m} | word_t)

Forward Pass:
1. Look up embedding for center word: v_t ∈ ℝ^100
2. Project to vocabulary (2m times, one per context position):
   For each j ∈ {t-m, ..., t+m} where j ≠ t:
   - logits_j = W_out * v_t + b  ∈ ℝ^7942
   - P(word_j | word_t) = softmax(logits_j)
3. Loss: -Σ_j log P(word_j | word_t)
```

**Why Skip-gram Works**:
- Each word pair (center, context) becomes a separate training example
- Rare words get more training signal (multiple context positions)
- More training pairs per sequence = better learning on small corpora

**When Skip-gram Excels**:
- Smaller corpora (higher variance, more training data needed)
- Rare words are important (each occurrence generates multiple pairs)
- Quality over speed (can train longer on fewer data points)

### Negative Sampling Optimization

The full softmax is expensive:

```
Full Softmax (Naive):
P(context | center) = exp(v_context · v_center) / Σ_{w=1}^{V} exp(v_w · v_center)
                      ↑                            ↑
                      O(1) per pair                O(V) computation!
                      For V = 7,942, this is expensive per update
```

Negative sampling reframes this as binary classification:

```
Problem: Predict whether (center_word, context_word) is real or noise

For each (center, context) pair:
- Positive example: (word_t, word_{t+j}) where j ∈ context
  Loss_pos = log(σ(v_context · v_center))  ← Maximize dot product
  
- Negative examples: Sample k words from noise distribution
  Loss_neg = Σ_{n=1}^k log(σ(-v_negative · v_center))  ← Minimize dot product

Total Loss per pair:
  L = log(σ(v_context · v_center)) + Σ_{n=1}^k log(σ(-v_n · v_center))
                                     ↑ k ≈ 5-10 (much smaller than V!)
```

**Why This Works**:
- Only k negative samples needed (vs V-1 in full softmax)
- Binary cross-entropy loss pushes related words together, unrelated apart
- Noise distribution: P_noise(w) ∝ count(w)^0.75
  - Upweight rare words so they appear as negatives frequently
  - Downweight common words (common words rarely informative negatives)

## Evaluation Metrics Interpretation

### Cosine Similarity

```
cos(u, v) = (u · v) / (||u|| ||v||)  ∈ [-1, 1]

Interpretation:
  1.0  ← Perfect alignment (same direction in embedding space)
  0.9+ ← Very similar (tight semantic cluster)
  0.7-0.8 ← Related but distinct
  0.5 ← Moderately related
  0.0 ← Orthogonal (no relationship captured)
  <0  ← Opposite directions (rare; means model found anti-correlations)
```

In our results:
- CBOW model: "student" → "assistantship" (similarity 0.9049)
  - Both relate to academic participation and support
  - High similarity = model correctly grouped related concepts

### Vector Analogy via Offset

```
Problem: Complete analogy "A is to B as C is to ?"

Solution: Use vector offset
  analogy(A, B, C) = arg max_w cos( v_B - v_A + v_C, v_w )

Intuition:
  If "king" relates to "man" as "queen" relates to "woman":
  - v_king - v_man ≈ v_queen - v_woman (same relationship vector)
  - v_queen - v_woman represents "femininity"
  - So: v_woman + (v_queen - v_woman) = close to v_king!

Our example: "UG is to BTech as PG is to ?"
  v_BTech - v_UG represents "undergraduate program structure"
  v_PG + (v_BTech - v_UG) should be close to postgrad program
  Model returns "ds" (Data Science master program) ✓ Correct!
```

## Actual Results from Our Corpus

### Best Performing Model: cbow_dim100_win5_neg5

```
TARGET: "student"
Neighbors:
  1. allowed (0.9087)      ← Study permissions
  2. assistantship (0.9049) ← Student funding
  3. restart (0.8954)      ← Continuation status
  4. liable (0.8926)       ← Legal responsibility
  5. candidate (0.8909)    ← Alternative status

Why so similar (0.90+)?
  The word "student" appears in contexts with concrete policy terms:
  "students allowed to ...", "student assistantship", "when student can restart"
  These co-occurrence patterns create tight semantic clustering.
```

```
TARGET: "research"
Neighbors:
  1. proposal (0.7730)     ← Grant/project submission
  2. appoint (0.7618)      ← New research staff
  3. expertise (0.7516)    ← Research capability
  4. consultation (0.7501) ← Advisory service
  5. excellence (0.7265)   ← Quality descriptor

Why less similar (0.72-0.77) than "student"?
  "Research" appears in MORE DIVERSE contexts:
  - "research proposal" (grant)
  - "research consultant" (advisor)
  - "research excellence" (metric)
  - "research group" (organization)
  Diversity of contexts → lower average similarity to any single neighbor
```

---

# Problem 2: RNN Implementations Deep-Dive

## Dataset Preparation: Teacher Forcing Setup

### Name Encoding Example: "Priya"

```
Raw: "Priya" (5 characters)

Step 1: Lowercase & Character Mapping
  'p' → char2idx['p'] = 19
  'r' → char2idx['r'] = 24
  'i' → char2idx['i'] = 12
  'y' → char2idx['y'] = 27
  'a' → char2idx['a'] = 3

Step 2: Add Special Tokens
  <SOS> = index 1
  <EOS> = index 2

Step 3: Create Training Pair
  Input Sequence:  [1, 19, 24, 12, 27, 3]     (SOS + char indices)
  Target Sequence: [19, 24, 12, 27, 3, 2]     (char indices + EOS)

Step 4: Batch Processing
  For batch of |B| names with max length L:
  
  Batch Input Shape:  (|B|, L) with PAD tokens = 0
  Example:
    Name1: [1, 19, 24, 12, 27, 3]
    Name2: [1, 18, 15, 0,  0,  0]  (shorter name padded with 0)
    Name3: [1, 17, 19, 25, 4, 5]
    
  Network expects: (batch=3, seq_len=6)
  
Step 5: Loss Computation
  CrossEntropyLoss(logits, targets) where:
  - logits: (batch=3, seq_len=6, vocab_size=30)
  - targets: (batch=3, seq_len=6)
  
  Loss computed only on non-padding positions:
  L = (1/N_valid) * Σ_position CE(logits, target) where target[i,j] ≠ 0
```

## Model 1: Vanilla RNN - Detailed Forward Pass

```python
class VanillaRNN(nn.Module):
    def forward(self, x, hidden):
        # x: (batch=32, seq_len=8) - character indices
        # hidden: (1, 32, 64) - previous hidden state
        
        # Step 1: Embedding
        embedded = self.embedding(x)  # (32, 8, 32) - embed_dim=32
        
        # Step 2: RNN Layer
        rnn_output, hidden = self.rnn(embedded, hidden)
        # rnn_output: (32, 8, 64) - one hidden state per time step
        
        # Step 3: Linear projection
        logits = self.fc(rnn_output)  # (32, 8, 30) - vocab_size=30
        
        return logits, hidden

# Forward Pass at Each Time Step:
# h_t = tanh(W_hh * h_{t-1} + W_xh * x_t + b)
#
# Concrete computation:
# h_0 = zeros(1, 32, 64)
# 
# t=0: x_0 = embed(<SOS>)
#      h_0 = tanh(W_hh @ h_{-1} + W_xh @ x_0 + b)
#      logits_0 = W_fc @ h_0  → P(next char | <SOS>)
#      Expected: high probability on starting letters (a, d, s)
#
# t=1: x_1 = embed(sampled_char_0)  [ground truth during training, sampled during generation]
#      h_1 = tanh(W_hh @ h_0 + W_xh @ x_1 + b)
#      logits_1 = W_fc @ h_1
#      Expected: probability depends on first char (if 'p', boost 'r', 'h'; if 'a', boost 'n', 'r')
#
# ...continues for seq_len iterations
```

**Vanishing Gradient Problem Visualization**:

```
Forward Pass:  <SOS> → 'p' → 'r' → 'i' → 'y' → 'a' → <EOS>
               h_0   h_1   h_2  h_3  h_4  h_5  h_6

Backward Pass (Backprop Through Time):
∂L/∂h_6 = ...
∂L/∂h_5 = (∂L/∂h_6) * (∂h_6/∂h_5) = ... * tanh'(.)
∂L/∂h_4 = (∂L/∂h_5) * (∂h_5/∂h_4) = ... * tanh'(.) * tanh'(.)
∂L/∂h_3 = (∂L/∂h_4) * (∂h_4/∂h_3) = ... * tanh'(.) * tanh'(.) * tanh'(.)
          ↑ Each tanh'(x) ∈ [-1, 1], usually ≈ 0.1-0.5
          Product of 3+ numbers < 0.5 → gradient becomes negligible!

After 6 time steps: gradient ≈ original * (0.1)^5 ≈ 10^-5 * original
Training signal from <SOS> state becomes ZERO by the time it reaches 'a'!

Result: First character has almost no influence on later predictions
        Model forgets it started with 'p' by the time it reaches position 5
```

## Model 2: LSTM - Gating Mechanism Deep-Dive

```python
class LSTM(nn.Module):
    def forward(self, x, (h_0, c_0)):  # h = hidden, c = cell state
        # Let W be [W_forget || W_input || W_cell || W_output]  (4*hidden_size, embed_dim+hidden_size)
        
        for t in range(seq_len):
            x_t = embedded[t]  # (batch, embed_dim)
            
            # Concatenate previous hidden + current input
            combined = cat([h_{t-1}, x_t])  # (batch, embed_dim + hidden_size)
            
            # Compute all 4 gates
            gates = W @ combined + b
            f_t, i_t, cell_cand, o_t = gates.split(hidden_size)
            
            f_t = sigmoid(f_t)       # Forget gate: [0,1] - keep fraction of old cell state
            i_t = sigmoid(i_t)       # Input gate: [0,1] - write fraction of new candidate
            cell_cand = tanh(cell_cand)  # Cell candidate: [-1,1] - proposed new values
            o_t = sigmoid(o_t)       # Output gate: [0,1] - expose fraction of cell state
            
            # Update cell state (the HIGHWAY for gradients!)
            c_t = f_t * c_{t-1} + i_t * cell_cand
            #     forget old    +  write new
            
            # Update hidden state (what network uses for prediction)
            h_t = o_t * tanh(c_t)
            
            # Predict next character
            logits_t = W_fc @ h_t
```

**Why Cell State Solves Vanishing Gradients**:

```
c_t = f_t * c_{t-1} + i_t * cell_cand

Backprop through cell state:
∂L/∂c_t = ...
∂L/∂c_{t-1} = (∂L/∂c_t) * (∂c_t/∂c_{t-1}) = (∂L/∂c_t) * f_t

Key insight: If model learns to set f_t ≈ 1.0 (forget gate OPEN):
∂L/∂c_{t-1} ≈ (∂L/∂c_t) * 1.0 = (∂L/∂c_t)

Gradient propagates UNCHANGED through many steps!
This is why gradients survive: cell state acts as highway for information.

Example: "PhDstudentscantake..." (10+wordsbeforetarget)
LSTM: Forget gate learns to keep it open until pos 20, then can retrieve
      "PhD" information
Vanilla: No such mechanism; gradient decays exponentially
```

**LSTM Gate Intuitions**:

```
Forget Gate (f_t):
  - If f_t = 0: Erase all previous information (reset memory)
  - If f_t = 1: Keep everything from previous step
  - Example: When generating names, f_t might learn:
    - Stay ≈ 1 throughout (accumulate all previous chars)
    - vs. Drop to 0 at punctuation (irrelevant context before)

Input Gate (i_t):
  - If i_t = 0: Don't write new information
  - If i_t = 1: Overwrite entirely with new input
  - Example: When should we update our running model of the name?
    - i_t ≈ 1 for most positions (names usually concatenate chars)
    - i_t ≈ 0 for padding positions (ignore padding)

Output Gate (o_t):
  - If o_t = 0: Hide internal memory from hidden state (don't expose)
  - If o_t = 1: Let everything through
  - Example: 
    - Each position needs different information for next char
    - o_t learns to expose relevant parts of memory
    - "After 'Pr', expose vowel likelihood; after 'py', expose ending patterns"
```

## Model 3: Attention - Interpretability & Mechanics

```python
def causal_self_attention(rnn_output, hidden_size):
    # rnn_output: (batch=32, seq_len=8, hidden_size=64)
    # Target: For each position t, attend to positions 0..t only
    
    batch, seq_len, d_model = rnn_output.shape
    
    # Generate Q, K, V (same tensor in self-attention)
    Q = rnn_output @ W_q  # (32, 8, 64)
    K = rnn_output @ W_k
    V = rnn_output @ W_v
    
    # Compute attention scores
    scores = (Q @ K.T) / sqrt(d_model)  # (32, 8, 8)
    # scores[b, t, t'] = similarity between position t and t'
    
    # Create causal mask
    causal_mask = torch.tril(torch.ones(seq_len, seq_len))  # lower triangular
    causal_mask = causal_mask.masked_fill(causal_mask == 0, -1e9)
    # Result:
    #   [[  0,   0,   0,   0],
    #    [ 0,     0,   0,   0],
    #    [ 0,   0,     0,   0],
    #    [ 0,   0,   0,     0]]
    #  becomes:
    #   [[  0, -1e9, -1e9, -1e9],
    #    [ 0,   0, -1e9, -1e9],
    #    [ 0,   0,   0, -1e9],
    #    [ 0,   0,   0,   0]]
    
    # Apply mask before softmax
    scores = scores + causal_mask  # broadcast across batch
    
    # Softmax (large negative numbers → softmax → ~0)
    attention_weights = softmax(scores, dim=-1)  # (32, 8, 8)
    # attention_weights[b, t, :] now sums to 1
    # attention_weights[b, t, t':] ≈ 0 for t' > t (future positions ignored)
    
    # Weighted sum of values
    context = attention_weights @ V  # (32, 8, 64)
    # context[b, t] = weighted sum of V[b, 0:t+1]
    #               = information from all past positions, weighted
    
    return context
```

**Example: Name "Aya"**

```
At position t=0 (generating 'A'):
  - Can only attend to position 0 (just the SOS token)
  - attention_weights[0] = [1.0, 0.0, 0.0]
  - context[0] = V[0] (SOS information only)
  
At position t=1 (generating 'Y', knowing first char 'A'):
  - Can attend to positions 0 and 1
  - attention_weights[1] might be = [0.3, 0.7]  (mostly weight on 'A')
  - context[1] = 0.3 * V[SOS] + 0.7 * V[A]
  - Model learns: "If first char is 'A', boost vowel probability for position 2"
  
At position t=2 (generating end, knowing "Ay"):
  - Can attend to positions 0, 1, 2
  - attention_weights[2] might be = [0.1, 0.2, 0.7]  (mostly current 'Y')
  - context[2] = 0.1 * V[SOS] + 0.2 * V[A] + 0.7 * V[Y]
  - Model learns: "If pattern is 'Ay', predict <EOS> (end letter)"
```

**Interpretability Gain**:

Unlike LSTM (gate operations hidden), attention weights are **directly readable**:

```
Visualization of attention_weights[b=0, t=2]:
  [0.1, 0.2, 0.7] means:
  - 10% attention to position 0 (SOS)
  - 20% attention to position 1 (first character)
  - 70% attention to position 2 (current character)
  
This reveals: "The model primarily uses what it just predicted,
              with some look-back to initial signal"
              
Compare to LSTM: All internal; can't directly read logic
```

---

# Training Procedures & Loss Functions

## Gradient Clipping: Preventing Explosions

```python
def train_step(model, input_batch, target_batch, optimizer, clip_norm=1.0):
    hidden = model.init_hidden(batch_size=32)
    
    # Forward pass
    logits, hidden = model(input_batch, hidden)
    # logits: (32, seq_len, vocab_size)
    
    # Loss
    loss = criterion(logits.view(-1, vocab_size), target_batch.view(-1))
    # cross entropy loss over all positions
    
    # Backward pass
    optimizer.zero_grad()
    loss.backward()  # Computes ∂L/∂W for all parameters
    
    # Gradient clipping (CRITICAL for RNNs)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
    # If ||∇L|| > clip_norm, rescale: ∇L ← ∇L * (clip_norm / ||∇L||)
    
    # Optimization step
    optimizer.step()
    
    return loss
```

**Why Clipping Matters**:

```
Gradient Explosion:
  At layer t, ∂L/∂W_t = ∂L/∂h_t * (W_{t+1} * W_{t+2} * ... * W_T)
  If each W has max eigenvalue > 1, product grows exponentially!
  Result: ∇L becomes infinity → NaN training
  
With clipping:
  1. Compute ∇L (might be very large)
  2. Compute norm: ||∇L|| = sqrt(Σ (∂L/∂W_ij)^2)
  3. If ||∇L|| > threshold:
       ∇L ← ∇L * (threshold / ||∇L||)
  4. Now all updates are bounded; training stays stable
```

## CrossEntropyLoss with Padding Ignored

```python
# Standard CrossEntropyLoss ignores index 0 (padding)
criterion = nn.CrossEntropyLoss(ignore_index=0)

# For each position t:
# CE(logits_t, target_t) = -log(softmax(logits_t)[target_t])
#
# But if target_t == 0 (padding), this position is SKIPPED
# So loss is averaged only over valid (non-padding) positions

Example:
  Name 1: "Anya" → indices [<SOS>, a, n, y, a, <EOS>]  (length 6)
  Name 2: "Ray"  → indices [<SOS>, r, a, y, 0, 0, 0]   (padded to length 7)
  
  Loss computed only on positions 0-4 for both names
  Positions 5-6 of batch 2 ignored (gradient = 0 there)
```

---

# Generation Algorithms & Sampling

## Temperature Scaling Details

```python
def generate_with_temperature(model, SOS_token, temperature=0.8):
    # After RNN forward pass:
    logits = [3.2, 1.8, -0.5, 2.1, ...]  # 30 vocab values
    
    # Temperature = 1.0 (baseline):
    probs = softmax(logits / 1.0)
    # → [0.31, 0.18, 0.02, 0.25, ...] (fairly confident)
    
    # Temperature = 0.8 (conservative):
    probs = softmax(logits / 0.8)
    #      = softmax([4.0,  2.25, -0.625, 2.625, ...])  (divide smaller!)
    # → [0.48, 0.15, 0.001, 0.17, ...]  (very confident! small temp = sharp)
    
    # Temperature = 2.0 (adventurous):
    probs = softmax(logits / 2.0)
    #      = softmax([1.6, 0.9, -0.25, 1.05, ...])  (divide bigger!)
    # → [0.20, 0.14, 0.08, 0.18, ...]  (very unsure! large temp = flat)
    
    # We use 0.8 because:
    # - Not too confident (0.8 < 1.0) → reasonable diversity
    # - But still committed (0.8 > 0.5) → phonetically plausible
    # - Results: 85-87% novel names, 96-98% unique
```

## Multinomial Sampling vs. Argmax

```python
# During training: Use argmax (deterministic greedy)
# Problem: Always picks most likely char
# Result: "Anuuuuuuuuuuuu" (gets stuck in loop for common ending)

# During generation: Use multinomial sampling (random from distribution)
# probs = [0.48, 0.15, 0.001, 0.17, ...] (sums to 1)
# torch.multinomial(probs, num_samples=1) → randomly sample index
# Weighted by probability: high-prob chars more likely, but not guaranteed
# Result: Diverse outputs even from same model

# Example 1 run:
# Position 0: probs on 'a' = 0.31 → sample 'a' (random)
# Position 1: probs on 'n' = 0.22 → sample 'n'
# Position 2: probs on 'y' = 0.18 → sample 'y'
# → "any" (valid word)

# Example 2 run (same model, same starting token):
# Position 0: probs on 'a' = 0.31 → sample 'a' (random)
# Position 1: probs on 'n' = 0.22 → sample 'k' (0.05 prob)
# Position 2: probs on 'i' = 0.19 → sample 'i'
# → "aki" (made-up name, still plausible)

# This is why we get 87.5% novelty!
```

## Generation Loop Pseudocode

```
function generate_name(model, temperature=0.8, max_length=15):
    hidden = model.init_hidden(batch_size=1)
    
    output_chars = []
    current_char = SOS_TOKEN  (index 1)
    
    for step in 0..max_length:
        # Get logits for next character
        logits, hidden = model(embed(current_char), hidden)
        logits = logits / temperature  (temperature scaling)
        
        # Convert to probability distribution
        probs = softmax(logits)  (sums to 1)
        
        # Sample next character
        next_char = multinomial(probs)  (random sample weighted by probs)
        
        # Stop if we predicted end-of-sequence
        if next_char == EOS_TOKEN:
            break
        
        # Otherwise, add to output and continue
        output_chars.append(next_char)
        current_char = next_char  (feed prediction back in)
    
    return join(output_chars)  ("Priya")
```

**Why Feeding Predictions Back is Critical**:

```
During training (Teacher Forcing):
  Step 1: Feed ground truth char → model sees correct context
  Step 2: Feed ground truth char → guaranteed good context
  
During generation (Autoregressive):
  Step 1: feed <SOS> → model predicts 'p'
  Step 2: Feed predicted 'p' → model uses its own prediction
  Step 3: Feed predicted 'r' → model uses its own prediction
  ...
  
If model makes a mistake at step 1: "Feeds wrong char at step 2"
  - But training prepared for this! Model saw varied contexts.
  - Dropout and regularization simulate wrong inputs during training
  
This is called "exposure bias" in literature: model is trained with
perfect context but tested with its own (imperfect) context. We mitigate
with dropout, which forces robustness.
```

---

## Summary: Complete Training → Generation Pipeline

```
TRAINING:
  1. Load names → 1000 samples
  2. For each epoch:
    a. Load batch of names
    b. Encode: name → (input_ids, target_ids)
    c. Forward pass: logits = model(input_ids)
    d. Compute loss: L = CrossEntropy(logits, target_ids, ignore 0)
    e. Backward: compute ∂L/∂W
    f. Clip gradients: ||∂L/∂W|| → clipped if > 1.0
    g. Update: W ← W - lr * ∂L/∂W
  3. Save checkpoint

GENERATION:
  1. Load checkpoint
  2. For num_names iterations:
    a. Set hidden = zero
    b. Set output = []
    c. Set current = <SOS>
    d. For max_steps:
      - logits = model(embed(current), hidden)
      - probs = softmax(logits / temperature)
      - next = multinomial(probs)
      - if next == <EOS>: break
      - output.append(next)
      - current = next
    e. Decode: output_ids → name string
  3. Write 200 names to file

EVALUATION:
  1. Check novelty: % not in training set
  2. Check diversity: % unique
  3. Check length: should average 5.9 chars
  4. Check realism: human rating on phonetics
```

