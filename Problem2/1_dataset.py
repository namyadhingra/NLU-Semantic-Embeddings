#1_dataset.py
#TASK-0: Dataset Preparation is alr done
#Reads TrainingNames.txt (1000 Indian names generated via LLM),
#validates the file, removes duplicates, strips whitespace,
#and prints a summary so we know what we're working with before training.
# and in case the file doesn't exist, this script prints instructions for generating it.


import os
from collections import Counter

# STEP 1 -- check the file exists before doing anything else

DATASET_PATH = "TrainingNames.txt"

if not os.path.exists(DATASET_PATH):
    # can't proceed without the data -- print instructions and exit cleanly
    print(f"ERROR: '{DATASET_PATH}' not found in the current directory.")
    print()
    print("To generate it, prompt an LLM with something like:")
    print('  "Generate 1000 unique Indian names (both male and female,')
    print('   a mix of traditional and modern). One name per line,')
    print('   no numbering, no extra text."')
    print()
    print("Then save the output as TrainingNames.txt in this folder.")
    exit(1)

# STEP 2 -- load and clean the names

with open(DATASET_PATH, encoding="utf-8") as f:
    raw_lines = f.readlines()

# strip whitespace from each line, skip any blank lines
# .title() normalises capitalisation: "aARAV" -> "Aarav"
all_names = [line.strip().title() for line in raw_lines if line.strip()]

raw_count = len(all_names)

# STEP 3 -- find and report duplicates BEFORE removing them
# we use Counter to count how many times each name appears
# anything with count > 1 is a duplicate

name_counts = Counter(all_names)

# duplicates_info is a dict: { "Aarav": 3, "Priya": 2, ... }
# only names that appear MORE than once are included
duplicates_info = {name: count for name, count in name_counts.items() if count > 1}

# print the duplicates clearly so we know exactly which ones to replace
if duplicates_info:
    print("=" * 50)
    print("  DUPLICATES FOUND")
    print("=" * 50)
    print(f"  {len(duplicates_info)} name(s) appear more than once:\n")
    for name, count in sorted(duplicates_info.items()):
        # show which line numbers they appear on -- makes it easy to find in the file
        line_numbers = [i + 1 for i, n in enumerate(all_names) if n == name]
        print(f"  '{name}'  (appears {count}x, at lines: {line_numbers})")
    print()
    print("  --> Please replace the duplicate entries in TrainingNames.txt")
    print("      then re-run this script to confirm they're resolved.\n")

    # also save the duplicates to a separate file for easy reference
    # so you don't have to scroll through the terminal output later
    with open("duplicates_report.txt", "w", encoding="utf-8") as f:
        f.write("DUPLICATES IN TrainingNames.txt\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Total duplicate names: {len(duplicates_info)}\n\n")
        for name, count in sorted(duplicates_info.items()):
            line_numbers = [i + 1 for i, n in enumerate(all_names) if n == name]
            f.write(f"  '{name}'  ({count}x)  -- lines: {line_numbers}\n")
    print("  Full duplicates list saved -> duplicates_report.txt\n")

else:
    print("  No duplicates found. Good to go!\n")

# STEP 4 -- remove duplicates while preserving order
# using dict.fromkeys() keeps insertion order (Python 3.7+)
# this keeps the FIRST occurrence of each name and drops the rest

unique_names = list(dict.fromkeys(all_names))
duplicate_count = raw_count - len(unique_names)

# STEP 5 -- compute some basic statistics about the dataset
# useful to understand what the model will be learning from

# character-level stats -- important because our model works char by char
all_chars = set(c.lower() for name in unique_names for c in name)

name_lengths = [len(name) for name in unique_names]
avg_len  = sum(name_lengths) / len(name_lengths)
min_len  = min(name_lengths)
max_len  = max(name_lengths)

# first-character distribution -- tells us how diverse the starts are
first_chars = Counter(name[0].upper() for name in unique_names)


# STEP 6 -- print summary

print("=" * 50)
print("       DATASET SUMMARY")
print("=" * 50)
print(f"  Raw lines read       : {raw_count}")
print(f"  Duplicates removed   : {duplicate_count}")
print(f"  Unique names         : {len(unique_names)}")
print(f"  Unique characters    : {len(all_chars)}  ->  {sorted(all_chars)}")
print(f"  Name length  avg     : {avg_len:.1f}")
print(f"  Name length  min/max : {min_len} / {max_len}")
print("=" * 50)
print("\n  Most common starting letters:")
for char, count in first_chars.most_common(10):
    bar = "#" * (count // 2)
    print(f"    {char}  {count:>4}  {bar}")

# STEP 7 -- write cleaned names back to file
# this ensures training uses the deduplicated, normalised version
# NOTE: this only removes duplicates from the file -- you still need to
# manually ADD replacement names to get back to 1000 if that's your target

with open(DATASET_PATH, "w", encoding="utf-8") as f:
    for name in unique_names:
        f.write(name + "\n")

print(f"\n  Cleaned names written back to '{DATASET_PATH}'")
if duplicate_count > 0:
    print(f"  NOTE: file now has {len(unique_names)} names (was {raw_count}).")
    print(f"  Add {duplicate_count} new unique name(s) to get back to {raw_count}.")
print("  Ready for training.\n")