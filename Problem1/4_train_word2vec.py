import numpy as np
import os
from collections import defaultdict

# -------------------------------------------------------------------------
# STEP 1: PREPARING THE DATA (THE "VOCABULARY" PHASE)
# -------------------------------------------------------------------------

# I need to load my tokens just like before, but now I have to 
# manually map every word to a unique ID. Computers hate strings, they love IDs.
sentences = []
all_tokens = []

# Mocking the load process from your previous script logic
# (In your real code, you'd use the os.listdir loop you already have)
for filename in sorted(os.listdir("corpus/clean")):
    filepath = os.path.join("corpus/clean", filename)
    with open(filepath, encoding="utf-8") as f:
        tokens = f.read().split()
        if tokens:
            sentences.append(tokens)
            all_tokens.extend(tokens)

# I need a way to look up a word's ID and an ID's word.
# Also, filtering out rare words (min_count=2) like Gensim does.
word_counts = defaultdict(int)
for token in all_tokens:
    word_counts[token] += 1

vocab = [word for word, count in word_counts.items() if count >= 2]
word2id = {word: i for i, word in enumerate(vocab)}
id2word = {i: word for i, word in enumerate(vocab)}
vocab_size = len(vocab)

print(f"--- DEBUG: Vocab built. Total unique words: {vocab_size} ---")

# STEP 2: HYPERPARAMETERS & INITIALIZATION

# Let's stick to one config for the scratch build: 
# Dim=100, Window=3, Negatives=5
dim = 100
window = 3
negative_samples = 5
learning_rate = 0.01
epochs = 5

# I need TWO weight matrices. 
# W1: The "Center Word" vectors (Input weights)
# W2: The "Context Word" vectors (Output weights)
# Standard practice: Initialize with small random numbers.
W_center = np.random.uniform(-0.5, 0.5, (vocab_size, dim))
W_context = np.random.uniform(-0.5, 0.5, (vocab_size, dim))

def sigmoid(x):
    # This squishes any number into a 0-1 range. 
    # Essential for binary classification (is this word a neighbor or not?)
    return 1 / (1 + np.exp(-x))

# STEP 3: THE TRAINING LOOP

print(f"--- DEBUG: Starting training for {epochs} epochs ---")

for epoch in range(epochs):
    total_loss = 0
    
    for sentence in sentences:
        # Convert tokens to IDs, skipping the rare ones we ignored
        sent_ids = [word2id[w] for w in sentence if w in word2id]
        
        for i, center_id in enumerate(sent_ids):
            # 1. Define the Window
            # I look 'window' spots back and 'window' spots forward
            start = max(0, i - window)
            end = min(len(sent_ids), i + window + 1)
            
            # These are the "Real" neighbors (Positive samples)
            context_ids = [sent_ids[j] for j in range(start, end) if i != j]
            
            for target_id in context_ids:
                # --- BACKWARD/FORWARD PASS ---
                
                # Center vector is our "current word"
                v_center = W_center[center_id] 
                
                # POSITIVE SAMPLE: Try to make the dot product between 
                # center and target word HUGE (close to 1 after sigmoid)
                score = np.dot(v_center, W_context[target_id])
                prediction = sigmoid(score)
                error = prediction - 1 # We wanted '1', we got 'prediction'
                
                # Save the gradient for center word update later
                grad_center = error * W_context[target_id]
                # Update context word vector immediately
                W_context[target_id] -= learning_rate * (error * v_center)
                
                # NEGATIVE SAMPLING: Pick words that AREN'T neighbors
                # We want their dot product to be TINY (close to 0)
                for _ in range(negative_samples):
                    neg_id = np.random.randint(0, vocab_size)
                    if neg_id == target_id: continue # skip if we accidentally picked the real one
                    
                    neg_score = np.dot(v_center, W_context[neg_id])
                    neg_prediction = sigmoid(neg_score)
                    neg_error = neg_prediction - 0 # We wanted '0'
                    
                    # Accumulate gradient for center and update context weights
                    grad_center += neg_error * W_context[neg_id]
                    W_context[neg_id] -= learning_rate * (neg_error * v_center)
                
                # Finally, update the center word vector
                W_center[center_id] -= learning_rate * grad_center
                
    # Basic debugging output to see if it's actually running
    print(f"Epoch {epoch+1}/{epochs} completed.")

# STEP 4: SAVING & WRAPPING UP

# In Word2Vec, the final "word vector" is usually just the W_center matrix.
os.makedirs("models", exist_ok=True)
# exist_ok means "don't throw an error if the directory already exists" - handy for multiple runs
# Saving as a numpy file since we aren't using Gensim's format
np.save("models/scratch_model_vectors.npy", W_center)

print("\n--- DEBUG: Training Finished! ---")
print(f"Final matrix shape: {W_center.shape}")
print("Example vector for first word in vocab:")
print(W_center[0][:5], "...") # Show first 5 dimensions