import os
from pathlib import Path

# Change this to your folder's path (or leave as "." if you put the script inside the folder)
folder_path = Path(".")

# Get all .txt files, sorted alphabetically (case-insensitive)
files = sorted(folder_path.glob("*.txt"), key=lambda p: p.name.lower())

for file in files:
    text = file.read_text(encoding="utf-8", errors="ignore")
    word_count = len(text.split())
    # Prints "filename [TAB] word_count" so you can verify alignment when pasting
    print(f"{word_count}\t")