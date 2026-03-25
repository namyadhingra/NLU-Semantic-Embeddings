"""
3_stats_and_wordcloud.py
Reads clean corpus and reports:
  - Total number of documents
  - Total number of tokens
  - Vocabulary size
  - Top 20 most frequent words
  - Word cloud image saved as wordcloud.png
"""

import os
from collections import Counter
from wordcloud import WordCloud
import matplotlib.pyplot as plt

clean_dir = "corpus/clean"
files = sorted(os.listdir(clean_dir))

all_tokens = []

for filename in files:
    with open(os.path.join(clean_dir, filename), encoding="utf-8") as f:
        tokens = f.read().split()
    all_tokens.extend(tokens)

vocab = set(all_tokens)
freq  = Counter(all_tokens)

# ── Print and save stats ──────────────────────────────────────────────────────

os.makedirs("reports", exist_ok=True)

lines = []
lines.append("=" * 40)
lines.append("       DATASET STATISTICS")
lines.append("=" * 40)
lines.append(f"  Total documents : {len(files)}")
lines.append(f"  Total tokens    : {len(all_tokens)}")
lines.append(f"  Vocabulary size : {len(vocab)}")
lines.append("=" * 40)
lines.append("\n  Top 20 most frequent words:\n")
for word, count in freq.most_common(20):
    lines.append(f"    {word:<20} {count}")

# Print to screen
for line in lines:
    print(line)

# Append to the same reports file so both scripts' output lives together
with open("reports/preprocessing_log.txt", "a", encoding="utf-8") as log:
    log.write("\n\n")
    for line in lines:
        log.write(line + "\n")

print("\nDataset statistics appended to reports/preprocessing_log.txt")

# ── Word cloud ────────────────────────────────────────────────────────────────

wc = WordCloud(width=1200, height=600, background_color="white",
               max_words=150, colormap="viridis")
wc.generate(" ".join(all_tokens))

plt.figure(figsize=(14, 7))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("Most Frequent Words in Corpus", fontsize=16)
plt.tight_layout()
plt.savefig("wordcloud.png", dpi=150)
plt.show()

print("\nWord cloud saved as wordcloud.png")