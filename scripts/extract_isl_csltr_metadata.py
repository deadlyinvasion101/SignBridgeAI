"""Extract annotation files from ISL_CSLRT_Corpus.zip using HTTP range requests."""

import requests
import struct
import zlib
import json
from pathlib import Path

url = 'https://data.mendeley.com/public-files/datasets/kcmpdxky7p/files/c14c8953-be53-4c7a-85d5-5bcd7e79d86e/file_downloaded'

# Load our saved archive contents
with open('SignBridgeAI/logs/isl_csltr_archive_contents.json', 'r', encoding='utf-8') as f:
    arc_data = json.load(f)

# Re-parse the entries for the 4 corpus_csv_files
import inspect_isl_csltr_zip

target_files = [
    'ISL_CSLRT_Corpus/corpus_csv_files/ISL Corpus sign glosses.csv',
    'ISL_CSLRT_Corpus/corpus_csv_files/ISL_CSLRT_Corpus details.xlsx',
    'ISL_CSLRT_Corpus/corpus_csv_files/ISL_CSLRT_Corpus_frame_details.xlsx',
    'ISL_CSLRT_Corpus/corpus_csv_files/ISL_CSLRT_Corpus_word_details.xlsx',
]

entries = inspect_isl_csltr_zip.entries
out_dir = Path('SignBridgeAI/datasets/metadata/isl_csltr')
out_dir.mkdir(parents=True, exist_ok=True)

for tf in target_files:
    entry = next((e for e in entries if e['filename'] == tf), None)
    if not entry:
        print(f"Could not find entry for {tf}")
        continue
    offset = entry['offset']
    print(f"\nExtracting {tf} (offset: {offset}, size: {entry['uncompressed_size']})...")
    
    # Read local header (30 bytes + fname + extra) + compressed payload (say up to 1MB or 2MB)
    fetch_len = min(2 * 1024 * 1024, entry['uncompressed_size'] + 5000)
    r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={offset}-{offset + fetch_len - 1}'}, timeout=20)
    raw = r.content
    
    if raw[:4] != b'PK\x03\x04':
        print(f"Invalid local header signature: {raw[:4]}")
        continue
    
    compression_method = struct.unpack('<H', raw[8:10])[0]
    comp_size = struct.unpack('<I', raw[18:22])[0]
    uncomp_size = struct.unpack('<I', raw[22:26])[0]
    fname_len = struct.unpack('<H', raw[26:28])[0]
    extra_len = struct.unpack('<H', raw[28:30])[0]
    
    header_size = 30 + fname_len + extra_len
    payload = raw[header_size:header_size + comp_size]
    
    if len(payload) < comp_size:
        # Fetch remaining
        print(f"Need more bytes: {len(payload)} of {comp_size}")
        r2 = requests.get(url, headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={offset + header_size}-{offset + header_size + comp_size - 1}'}, timeout=30)
        payload = r2.content
    
    # Decompress
    if compression_method == 0:
        data = payload
    elif compression_method == 8:
        decompressor = zlib.decompressobj(-15)
        data = decompressor.decompress(payload)
    else:
        print(f"Unknown compression method {compression_method}")
        continue
    
    out_file = out_dir / Path(tf).name
    out_file.write_bytes(data)
    print(f"Successfully saved {out_file.name} ({len(data)} bytes)")
