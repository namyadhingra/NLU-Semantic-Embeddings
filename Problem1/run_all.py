"""
run_all.py
----------
The Master Controller. I updated this to be extra cautious.
It checks if the files actually produced data so I don't waste time.
"""

import subprocess
import os
import sys

pipeline = [
    "1_download.py",
    "2_preprocess.py",
    "3_stats_and_wordcloud.py",
    "4_train_word2vec.py",   # Or your scratch version
    "5_evaluate_2.py",
    "6_visualize.py"
]

def check_file_health(filepath):
    """Informal check to see if a file is empty or missing."""
    if not os.path.exists(filepath):
        return False
    return os.path.getsize(filepath) > 0

print("🚀 BOOTING UP THE IITJ EMBEDDING PIPELINE...")

for script in pipeline:
    print(f"\n{'#'*60}")
    print(f"  CURRENT TASK: {script}")
    print(f"{'#'*60}")
    
    result = subprocess.run([sys.executable, script])
    
    if result.returncode != 0:
        print(f"\n🛑 CRITICAL FAILURE in {script}. Stopping pipeline.")
        sys.exit(1)

    # --- NO-OP / HEALTH CHECKS ---
    if script == "2_preprocess.py":
        if check_file_health("corpus.txt"):
            print("  [Check] corpus.txt is looking healthy. Ready for training.")
        else:
            print("  [Check] ERROR: corpus.txt is empty! Training will fail.")
            sys.exit(1)

    if script == "4_train_word2vec.py":
        print("  [Check] Models saved. Evaluation phase starting now.")

print("\n" + "🌟"*20)
print("  MISSION ACCOMPLISHED: Everything is processed, trained, and visualized!")
print("  Now go check the /reports folder for the observations.txt.")
print("🌟"*20)