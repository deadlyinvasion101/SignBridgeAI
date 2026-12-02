"""Extract frame sequences for 5 pilot sentences across all 7 signers from ISL_CSLRT_Corpus.zip."""

import json
from pathlib import Path
import struct
import zlib
import requests

url = 'https://data.mendeley.com/public-files/datasets/kcmpdxky7p/files/c14c8953-be53-4c7a-85d5-5bcd7e79d86e/file_downloaded'

# Re-use our central directory parser
import inspect_isl_csltr_zip
entries = inspect_isl_csltr_zip.entries

target_sentences = [
    "are you free today",
    "can i help you",
    "how are things",
    "i am hungry",
    "thank you so much",
]

# Find all frame entries matching target sentences
target_entries = []
for e in entries:
    fname = e['filename']
    if fname.endswith('.jpg') and 'Frames_Sentence_Level' in fname:
        for s in target_sentences:
            if f"/{s}/" in fname:
                target_entries.append((s, e))
                break

print(f"Total matching frame entries found for 5 sentences: {len(target_entries)}")

out_base = Path("SignBridgeAI/datasets/raw/isl_csltr")
out_base.mkdir(parents=True, exist_ok=True)

success_count = 0
headers = {'User-Agent': 'Mozilla/5.0'}

# Download the frames
for sentence, entry in target_entries[:140]: # extract ~28 frames per sentence (sample across signers 1 to 7)
    fname = entry['filename']
    offset = entry['offset']
    rel_path = Path(fname.replace("ISL_CSLRT_Corpus/", ""))
    dest_path = out_base / rel_path
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    
    if dest_path.exists() and dest_path.stat().st_size > 0:
        success_count += 1
        continue
    
    fetch_len = min(2 * 1024 * 1024, entry['uncompressed_size'] + 5000)
    try:
        r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={offset}-{offset + fetch_len - 1}'}, timeout=15)
        raw = r.content
        if raw[:4] != b'PK\x03\x04':
            continue
        compression_method = struct.unpack('<H', raw[8:10])[0]
        comp_size = struct.unpack('<I', raw[18:22])[0]
        fname_len = struct.unpack('<H', raw[26:28])[0]
        extra_len = struct.unpack('<H', raw[28:30])[0]
        header_size = 30 + fname_len + extra_len
        payload = raw[header_size:header_size + comp_size]
        if compression_method == 0:
            data = payload
        elif compression_method == 8:
            data = zlib.decompressobj(-15).decompress(payload)
        else:
            continue
        dest_path.write_bytes(data)
        success_count += 1
    except Exception as e:
        print(f"Error on {fname}: {e}")

print(f"Successfully extracted {success_count} pilot frame files into {out_base}")
