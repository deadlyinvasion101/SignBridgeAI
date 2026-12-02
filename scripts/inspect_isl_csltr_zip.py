"""Inspect the Central Directory of ISL_CSLRT_Corpus.zip via HTTP Range Requests."""

import requests
import struct
import json

url = 'https://data.mendeley.com/public-files/datasets/kcmpdxky7p/files/c14c8953-be53-4c7a-85d5-5bcd7e79d86e/file_downloaded'
total_size = 8905822924

# 1. Read last 65536 bytes to find EOCD
tail_size = 65536
start_byte = total_size - tail_size
r = requests.get(url, headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={start_byte}-{total_size-1}'}, timeout=15)
data = r.content

eocd_idx = data.rfind(b'PK\x05\x06')
if eocd_idx == -1:
    print("EOCD not found in last 64KB")
    exit(1)

# EOCD structure:
# offset 12: 4 bytes size of central directory
# offset 16: 4 bytes offset of central directory
cd_size = struct.unpack('<I', data[eocd_idx+12:eocd_idx+16])[0]
cd_offset = struct.unpack('<I', data[eocd_idx+16:eocd_idx+20])[0]

print(f"Central Directory Size: {cd_size} bytes ({cd_size/1024:.2f} KB)")
print(f"Central Directory Offset: {cd_offset}")

# Check if ZIP64 (if offset == 0xFFFFFFFF)
if cd_offset == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
    print("ZIP64 detected! Looking for ZIP64 EOCD Locator...")
    loc_idx = data.rfind(b'PK\x06\x07')
    if loc_idx != -1:
        zip64_eocd_offset = struct.unpack('<Q', data[loc_idx+8:loc_idx+16])[0]
        print(f"ZIP64 EOCD Offset: {zip64_eocd_offset}")
        # Fetch ZIP64 EOCD
        r_zip64 = requests.get(url, headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={zip64_eocd_offset}-{zip64_eocd_offset+56}'}, timeout=15)
        cd_size = struct.unpack('<Q', r_zip64.content[40:48])[0]
        cd_offset = struct.unpack('<Q', r_zip64.content[48:56])[0]
        print(f"True ZIP64 CD Size: {cd_size} bytes, CD Offset: {cd_offset}")

# Now fetch the Central Directory
print(f"Fetching Central Directory from byte {cd_offset} to {cd_offset + cd_size - 1}...")
r_cd = requests.get(url, headers={'User-Agent': 'Mozilla/5.0', 'Range': f'bytes={cd_offset}-{cd_offset + cd_size - 1}'}, timeout=30)
cd_data = r_cd.content

print(f"Fetched CD: {len(cd_data)} bytes. Parsing entries...")
pos = 0
entries = []
while pos < len(cd_data):
    if cd_data[pos:pos+4] != b'PK\x01\x02':
        break
    fname_len = struct.unpack('<H', cd_data[pos+28:pos+30])[0]
    extra_len = struct.unpack('<H', cd_data[pos+30:pos+32])[0]
    comment_len = struct.unpack('<H', cd_data[pos+32:pos+34])[0]
    uncompressed_size = struct.unpack('<I', cd_data[pos+24:pos+28])[0]
    local_header_offset = struct.unpack('<I', cd_data[pos+42:pos+46])[0]
    
    fname = cd_data[pos+46:pos+46+fname_len].decode('utf-8', errors='ignore')
    entries.append({
        'filename': fname,
        'uncompressed_size': uncompressed_size,
        'offset': local_header_offset
    })
    pos += 46 + fname_len + extra_len + comment_len

print(f"Total entries in ISL_CSLRT_Corpus.zip: {len(entries)}")
# Summary
dirs = [e['filename'] for e in entries if e['filename'].endswith('/')]
files = [e['filename'] for e in entries if not e['filename'].endswith('/')]
non_video_files = [e['filename'] for e in entries if not e['filename'].lower().endswith(('.mp4', '.avi', '.mov', '.jpg', '.png')) and not e['filename'].endswith('/')]

print(f"Directories: {len(dirs)}")
print(f"Files: {len(files)}")
print(f"Non-video files: {len(non_video_files)}")
print("Sample non-video files:")
for nvf in non_video_files[:20]:
    print("  ", nvf)

print("\nSample directories:")
for d in dirs[:15]:
    print("  ", d)

print("\nSample file entries:")
for f in files[:15]:
    print("  ", f)

# Save full archive manifest
with open('SignBridgeAI/logs/isl_csltr_archive_contents.json', 'w', encoding='utf-8') as out:
    json.dump({'total_entries': len(entries), 'dirs': dirs, 'non_video_files': non_video_files, 'sample_files': files[:100]}, out, indent=2)
print("Saved archive contents to SignBridgeAI/logs/isl_csltr_archive_contents.json")
