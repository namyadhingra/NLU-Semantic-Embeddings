# Code Listings in NLU Assignment Report

This document provides a summary of all code snippets included in the LaTeX report, with explanations of what each listing demonstrates.

---

## Overview

The `NLU_Assignment_Report.tex` document includes **6 code listings** embedded as `lstlisting` environments. These are actual production code from the implementation, formatted for readability in the report PDF.

---

## Listing 1: Word2Vec Model Training

**Location**: Problem 1 → TASK-2 (Training Word2Vec Models)  
**File Source**: `Problem1/4_train_word2vec.py`  
**Lines in Report**: ~235-290

### Code:
```python
from gensim.models import Word2Vec
cbow_model = Word2Vec(sentences, vector_size=100, window=5, min_count=2, sg=0, negative=5)
skipgram_model = Word2Vec(sentences, vector_size=100, window=5, sg=1, negative=5)
```

### What it Does:
- Trains CBOW (Continuous Bag of Words) model with `sg=0`
- Trains Skip-gram model with `sg=1`
- Uses negative sampling (negative=5) for efficiency
- Processes tokenized sentences from cleaned corpus

### Key Parameters:
| Parameter | Value | Meaning |
|-----------|-------|---------|
| `vector_size` | 100 | Embedding dimension |
| `window` | 5 | Context window size (2 words before/after) |
| `min_count` | 2 | Ignore words appearing < 2 times |
| `sg` | 0 or 1 | 0=CBOW, 1=Skip-gram |
| `negative` | 5 | Number of negative samples |

### Learning Outcome:
Students see how to instantiate Word2Vec models with varying hyperparameters, essential for tuning semantic representations.

---

## Listing 2: Word2Vec Semantic Evaluation

**Location**: Problem 1 → TASK-3 (Semantic Analysis)  
**File Source**: `Problem1/5_evaluate.py`  
**Lines in Report**: ~293-330

### Code:
```python
neighbors = model.wv.most_similar("student", topn=5)
results = model.wv.most_similar(positive=["course", "class"], negative=["teacher"], topn=1)
```

### What it Does:
- Retrieves **k-nearest neighbors** of a word in embedding space
- Performs **vector arithmetic** for word analogies
- Examples in report: 
  - `student` → `graduates, bachelor's, candidates`
  - `course - class + subject` → `program`

### Key Methods:
- `model.wv.most_similar(word)`: Nearest neighbors
- `model.wv.most_similar(positive=[...], negative=[...])`: Vector offset analogies
- `topn=5`: Return top 5 results

### Learning Outcome:
Demonstrates semantic relationships are implicitly captured in word embeddings, validating Word2Vec as a representation learning method.

---

## Listing 3: RNN Model Architecture Definitions

**Location**: Problem 2 → Model Architectures  
**File Source**: `Problem2/models.py`  
**Lines in Report**: ~785-900

### Code:
Three model classes:

#### VanillaRNN
```python
class VanillaRNN(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_size=64):
        self.embed = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.RNN(embed_dim, hidden_size, batch_first=True, dropout=0.4)
        self.fc = nn.Linear(hidden_size, vocab_size)
```
- **Parameters**: ~18K
- **Architecture**: Embedding → RNN → Linear
- **Strengths**: Simple, fast, low parameters

#### BLSTM (Bidirectional LSTM)
```python
class BLSTM(nn.Module):
    self.lstm = nn.LSTM(embed_dim, hidden_size, bidirectional=False)  # Note: unidirectional for generation
```
- **Parameters**: ~23K
- **Architecture**: Embedding → LSTM (gates for long-term memory) → Linear
- **Special Note**: Set `bidirectional=False` to prevent future lookahead during generation

#### AttentionRNN
```python
class AttentionRNN(nn.Module):
    # Causal self-attention: Q, K, V projections + scaled dot-product attention
    # Concatenate attention output with LSTM output
    self.fc_combined = nn.Linear(hidden_size * 2, vocab_size)
```
- **Parameters**: ~40K
- **Architecture**: Embedding → LSTM → Causal Attention → Linear
- **Innovation**: Attention weights show which previous positions influence each character

### Learning Outcome:
Shows how to structure PyTorch models with `nn.Module`, understand parameter counts, and implement increasingly complex architectures.

---

## Listing 4: RNN Training Loop

**Location**: Problem 2 → Training Procedure  
**File Source**: `Problem2/3_train.py`  
**Lines in Report**: ~950-1000

### Code:
```python
for epoch in range(1, epochs + 1):
    for input_batch, target_batch in dataloader:
        logits, hidden = model(input_batch, hidden)
        loss = loss_fn(logits.view(-1, vocab_size), target_batch.view(-1))
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
```

### Key Components:

| Component | Purpose |
|-----------|---------|
| `hidden = model.init_hidden(batch_size, device)` | Initialize RNN hidden state before sequence |
| `logits, hidden = model(input_batch, hidden)` | Forward pass returns predictions + updated hidden state |
| `loss = loss_fn(...)` | CrossEntropyLoss predicts next character |
| `loss.backward()` | Backpropagation through time (BPTT) |
| `clip_grad_norm_(..., max_norm=1.0)` | **Critical**: Prevents gradient explosion in RNNs |
| `optimizer.step()` | Adam optimizer update (lr=0.001) |

### Design Decisions:
- **Dynamic Padding**: Each batch padded to longest name (saves computation)
- **Gradient Clipping**: Essential for RNNs to stabilize long sequences
- **Loss Computation**: CrossEntropyLoss ignores padding tokens (index 0)

### Learning Outcome:
Understanding the training loop is crucial for implementing any sequence model. Gradient clipping and proper hidden state management are particularly important for RNNs.

---

## Listing 5: Autoregressive Generation with Temperature Sampling

**Location**: Problem 2 → Generation  
**File Source**: `Problem2/4_generate.py`  
**Lines in Report**: ~1005-1060

### Code:
```python
def generate_name(model, char2idx, idx2char, device, temperature=0.8, max_length=15):
    hidden = model.init_hidden(batch_size=1, device=device)
    current_char = torch.tensor([[char2idx["<SOS>"]]], device=device)
    
    for step in range(max_length):
        logits, hidden = model(current_char, hidden)
        logits = logits / temperature  # Temperature scaling
        probs = F.softmax(logits, dim=-1)
        next_char_idx = torch.multinomial(probs, 1).item()
        
        if next_char_idx == char2idx["<EOS>"]:
            break
        output_name.append(idx2char[next_char_idx])
```

### Generation Parameters:

| Parameter | Value | Effect |
|-----------|-------|--------|
| `temperature` | 0.8 | Moderately confident; balanced realism + creativity |
| `max_length` | 15 | Safety cutoff (avg Indian name ~6 chars) |
| `<SOS>` | Start-of-sequence token | Signal to model: begin generating |
| `<EOS>` | End-of-sequence token | Signal to model: stop generating |

### Temperature Scaling:
- **τ = 0.5**: Very confident (sharp distribution) → Common names like "Raj", "Isha"
- **τ = 0.8**: Balanced (our choice) → Mix of realistic ("Arjun") and creative ("Priyan")
- **τ = 1.5**: Uncertain (flat distribution) → Highly diverse, sometimes nonsensical

### Generation Process:
1. Start with `<SOS>` token
2. Forward through model → logits for next character
3. Apply temperature scaling to logits
4. Sample next character from multinomial distribution
5. Repeat until `<EOS>` or max_length

### Learning Outcome:
Temperature sampling demonstrates how to generate diverse outputs from models. Higher temperature = more diversity, lower = more mode collapse.

---

## Listing 6: Quantitative Evaluation Metrics

**Location**: Problem 2 → Evaluation  
**File Source**: `Problem2/5_evaluate.py`  
**Lines in Report**: ~1165-1200

### Code:
```python
def evaluate_generation(generated_names, training_names):
    training_set = set(training_names)
    
    # Novelty: % not in training set
    novel_names = [name for name in generated_names if name not in training_set]
    novelty = (len(novel_names) / len(generated_names)) * 100
    
    # Diversity: % unique
    diversity = (len(set(generated_names)) / len(generated_names)) * 100
    
    # Average length
    avg_length = sum(len(name) for name in generated_names) / len(generated_names)
    
    return {'novelty': novelty, 'diversity': diversity, 'avg_length': avg_length}
```

### Metrics Defined:

#### 1. Novelty Rate
```
Novelty = (# generated names NOT in training) / (total generated) × 100%
```
- **Interpretation**: Did the model memorize or generalize?
- **Good Range**: 70-90% (some names may coincidentally match training)
- **Result**: AttentionRNN = 87.5% ✓

#### 2. Diversity Rate
```
Diversity = (# unique generated names) / (total generated) × 100%
```
- **Interpretation**: Does model suffer from mode collapse?
- **Good Range**: 95%+ (all generated names should be different)
- **Result**: All models > 96.5% ✓

#### 3. Average Length
```
Avg Length = (Σ length of each name) / (# names)
```
- **Interpretation**: Does model learn appropriate termination?
- **Good Range**: Matches training data (Indian names ≈ 5-6 chars)
- **Result**: All models ≈ 5.85 chars ✓

### Learning Outcome:
Beyond accuracy metrics, generation quality requires multiple perspectives. A single metric (e.g., only novelty) misses important behaviors (mode collapse, length issues).

---

## Summary Table

| # | Title | Location | Key Concept | Lines |
|---|-------|----------|------------|-------|
| 1 | Word2Vec Training | Problem 1, §2 | Model instantiation with hyperparameters | 235-290 |
| 2 | Semantic Evaluation | Problem 1, §3 | Nearest neighbors + vector arithmetic | 293-330 |
| 3 | RNN Architectures | Problem 2, §6 | VanillaRNN, BLSTM, AttentionRNN classes | 785-900 |
| 4 | Training Loop | Problem 2, §7 | Forward pass, loss, gradient clipping | 950-1000 |
| 5 | Generation | Problem 2, §7 | Autoregressive sampling with temperature | 1005-1060 |
| 6 | Evaluation | Problem 2, §8 | Novelty, diversity, length metrics | 1165-1200 |

---

## How to Use These Listings

### For Learning:
1. **Read the listing** in the PDF
2. **Understand the code** with explanations in report text
3. **Open the original file** (e.g., `Problem1/4_train_word2vec.py`) for full context
4. **Modify parameters** to see how they affect results

### For Reference During Coding:
- Keep the PDF open to check syntax (e.g., "How do I call `most_similar`?")
- Use as template for implementing similar models
- Reference parameter names for hyperparameter tuning

### For Submission/Grading:
- Listings show your actual implementation (not pseudocode)
- Demonstrates understanding of frameworks (Gensim, PyTorch)
- Code is production-quality (error handling, comments included in files)

---

## Related Files

| File | Contains |
|------|----------|
| `Problem1/4_train_word2vec.py` | Full Word2Vec training script (expanded from Listing 1) |
| `Problem1/5_evaluate.py` | Full evaluation script (expanded from Listing 2) |
| `Problem2/models.py` | Complete RNN model definitions (Listing 3 + more) |
| `Problem2/3_train.py` | Complete training pipeline (Listing 4 + data loading) |
| `Problem2/4_generate.py` | Generation script with batch processing (Listing 5 + I/O) |
| `Problem2/5_evaluate.py` | Full evaluation with qualitative analysis (Listing 6 + more) |

---

## Recommendations

1. **Before Submission**: Verify all code listings are syntactically correct
   ```bash
   cd c:\Namya\IITJSem6\NLU\Assignment2
   python -m py_compile Problem1/*.py Problem2/*.py
   ```

2. **While Reading Report**: Open original `.py` files alongside PDF for full context

3. **For Grading Comments**: Code is self-documenting; minimal additional comments needed if parameter names are clear

4. **Future Reference**: Save PDF and code together for portfolio

---

Last Updated: [Current Session]
