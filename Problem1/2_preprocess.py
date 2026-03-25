"""
2_preprocess.py (UPDATED)
------------------------
Changes: Added a 'Master File' creation step to combine all cleaned 
tokens into one single corpus.txt for the final assignment deliverable.
"""

import os, re
import nltk
from nltk.tokenize import word_tokenize

# I'm downloading these because NLTK needs a 'map' to know where 
# sentences and words start/end.
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

os.makedirs("corpus/clean", exist_ok=True)

# These are the "noise" words I found on the IITJ site that don't help 
# with learning semantic meanings (footer links, etc.)
BOILERPLATE_WORDS = {"iitj", "home", "menu", "skip", "navigation", "cookie",
                     "copyright", "reserved", "rights", "www", "http", "https",
                     "back", "top", "click", "here", "login", "logout"}

def clean(text):
    # (i) Get rid of the junk: URLs, emails, and non-letters.
    text = re.sub(r"http\S+|www\S+", "", text)  
    text = re.sub(r"\S+@\S+", "", text)   
    text = re.sub(r"[^a-zA-Z\s]", " ", text)  # If it's not a letter, it's gone!
    text = re.sub(r"\s+", " ", text).strip()  # Clean up extra spaces
    
    # (ii) Break the big string into a list of individual words
    tokens = word_tokenize(text)

    # (iii) Everything to lowercase so 'Research' and 'research' are the same ID
    tokens = [t.lower() for t in tokens]

    # (iv) Filter: Only keep words if they are actual text and not boilerplate
    tokens = [t for t in tokens if len(t) >= 2 and t.isalpha() and t not in BOILERPLATE_WORDS]

    return tokens

raw_files = sorted(os.listdir("corpus/raw"))
print(f"Found {len(raw_files)} raw files.\n")

# --- DEBUGGING STEP: PREPARING THE MASTER FILE ---
# I'll create (or overwrite) the master corpus file here.
master_corpus_path = "corpus.txt"
with open(master_corpus_path, "w", encoding="utf-8") as master_f:
    # I'm just clearing it out/initializing it before the loop starts
    pass 

for filename in raw_files:
    raw_path = os.path.join("corpus/raw", filename)
    clean_path = os.path.join("corpus/clean", filename)

    with open(raw_path, encoding="utf-8") as f:
        text = f.read()

    tokens = clean(text)
    cleaned_sentence = " ".join(tokens)

    # Save the individual clean file (keeping this for Task-2 logic)
    with open(clean_path, "w", encoding="utf-8") as f:
        f.write(cleaned_sentence)

    # --- THE KEY ADDITION ---
    # Now, I'll append this specific document's tokens to the big master file.
    # I'm adding a newline \n so each original document is on its own line.
    with open(master_corpus_path, "a", encoding="utf-8") as master_f:
        if cleaned_sentence:
            master_f.write(cleaned_sentence + "\n")

    # Debugging output so I can see progress in the terminal
    print(f"  [DEBUG] Processed {filename}: {len(tokens)} tokens added to {master_corpus_path}")

print(f"\n✅ SUCCESS: All cleaned text combined into '{master_corpus_path}'")

# --- Logic for the Log File ---
os.makedirs("reports", exist_ok=True)
with open("reports/preprocessing_log.txt", "w", encoding="utf-8") as log:
    log.write("PREPROCESSING LOG\n" + "=" * 40 + "\n\n")
    # Checking the master file size for the log
    with open(master_corpus_path, "r", encoding="utf-8") as f:
        total_tokens = len(f.read().split())
    log.write(f"FINAL MASTER CORPUS (corpus.txt): {total_tokens} total tokens\n")