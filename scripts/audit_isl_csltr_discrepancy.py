"""Audit ISL-CSLTR 687 Videos vs 700 Expected Sequences Discrepancy.

Reconciles:
1. Videos_Sentence_Level (.mp4 files) vs expected 700 (100 sentences x 7 signers).
2. Frames_Sentence_Level (.jpg frame sequences across 7 signers).
3. ISL Corpus sign glosses.csv (101 sentence annotations).
4. ISL_CSLRT_Corpus details.xlsx and ISL_CSLRT_Corpus_frame_details.xlsx.
"""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
meta_dir = project_root / 'datasets' / 'metadata' / 'isl_csltr'

# 1. Load archive file index
with open(meta_dir / 'archive_file_index.json', 'r', encoding='utf-8') as f:
    entries = json.load(f)

# 2. Glosses
gloss_file = meta_dir / 'ISL Corpus sign glosses.csv'
glosses = {}
with open(gloss_file, 'r', encoding='utf-8', errors='ignore') as f:
    r = csv.reader(f)
    next(r)
    for row in r:
        if len(row) >= 2 and row[0].strip():
            glosses[row[0].strip().lower()] = row[1].strip()

print(f"Total sentences in glosses.csv: {len(glosses)}")

# 3. MP4 videos in Videos_Sentence_Level
mp4_entries = [e for e in entries if e['filename'].lower().endswith('.mp4')]
print(f"Total .mp4 entries in archive: {len(mp4_entries)}")

mp4_by_sent = defaultdict(list)
for e in mp4_entries:
    parts = e['filename'].replace('\\', '/').split('/')
    if len(parts) >= 4 and parts[1] == 'Videos_Sentence_Level':
        sent = parts[2].strip().lower()
        mp4_by_sent[sent].append(parts[3])

print(f"Total unique sentence folders in Videos_Sentence_Level: {len(mp4_by_sent)}")
total_videos = sum(len(v) for v in mp4_by_sent.values())
print(f"Total videos inside sentence folders: {total_videos}")

count_dist = Counter(len(v) for v in mp4_by_sent.values())
print(f"Distribution of video counts per sentence: {sorted(count_dist.items())}")

# Sentences with count != 7
abnormal = {s: len(v) for s, v in mp4_by_sent.items() if len(v) != 7}
print(f"\nSentences with video count != 7 ({len(abnormal)} sentences):")
for s, cnt in sorted(abnormal.items()):
    print(f"  '{s}': {cnt} videos -> {mp4_by_sent[s]}")

# Missing from videos
missing_from_videos = [s for s in glosses if s not in mp4_by_sent]
print(f"\nSentences in glosses.csv but MISSING entirely from Videos_Sentence_Level: {len(missing_from_videos)}")
for m in missing_from_videos:
    print(f"  Missing: '{m}' (Gloss: {glosses[m]})")

# Unannotated videos
unannotated_videos = [s for s in mp4_by_sent if s not in glosses]
print(f"\nVideo sentence folders NOT in glosses.csv: {len(unannotated_videos)}")
for u in unannotated_videos:
    print(f"  Unannotated: '{u}' ({len(mp4_by_sent[u])} videos)")

# 4. Check Frames_Sentence_Level for missing/abnormal sentences
frames_by_sent = defaultdict(lambda: defaultdict(list))
for e in entries:
    fname = e['filename'].replace('\\', '/')
    if fname.lower().endswith('.jpg') and 'frames_sentence_level' in fname.lower():
        parts = fname.split('/')
        if len(parts) >= 5:
            sent = parts[2].strip().lower()
            signer = parts[3].strip()
            frames_by_sent[sent][signer].append(parts[4])

print(f"\nTotal sentence folders in Frames_Sentence_Level: {len(frames_by_sent)}")
for m in missing_from_videos:
    if m in frames_by_sent:
        print(f"  Missing video sentence '{m}' DOES exist in Frames_Sentence_Level! Signers present: {list(frames_by_sent[m].keys())}")
    else:
        print(f"  Missing video sentence '{m}' NOT in Frames_Sentence_Level either!")

# 5. Filename-to-Signer mapping analysis
print("\n--- Filename to Signer Mapping in Videos_Sentence_Level ---")
sample_sent = "are you free today"
print(f"Files in '{sample_sent}': {mp4_by_sent[sample_sent]}")
print(f"Signers in Frames for '{sample_sent}': {list(frames_by_sent[sample_sent].keys())}")
