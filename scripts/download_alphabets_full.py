import os
import sys
import time
import zipfile
import urllib.request
from pathlib import Path

def download_and_extract_alphabets():
    target_dir = Path("SignBridgeAI/datasets/raw/phase2_alphabet/core/islan/ISLAN")
    target_dir.mkdir(parents=True, exist_ok=True)
    zip_path = target_dir / "Alphabets_full.zip"
    
    url = "https://data.mendeley.com/public-files/datasets/rc349j45m5/files/db0df065-3190-45ed-9f1f-53bf257a41f8/file_downloaded"
    print(f"Connecting to Mendeley direct file download: {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "SignBridgeAI-Downloader/1.0"})
    
    start_time = time.time()
    with urllib.request.urlopen(req) as resp:
        total_size = int(resp.headers.get("Content-Length", 0))
        print(f"Total Alphabets.zip size: {total_size} bytes ({round(total_size / (1024*1024), 2)} MB)")
        
        downloaded = 0
        chunk_size = 1024 * 1024 * 4 # 4MB chunks
        last_log = time.time()
        
        with open(zip_path, "wb") as out_file:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if time.time() - last_log > 4.0:
                    percent = (downloaded / total_size) * 100 if total_size else 0
                    mb = downloaded / (1024 * 1024)
                    speed = mb / (time.time() - start_time)
                    print(f"Downloaded {mb:.1f} MB ({percent:.1f}%) at {speed:.2f} MB/s...")
                    last_log = time.time()
                    
    total_time = time.time() - start_time
    print(f"Alphabets download complete: {zip_path.stat().st_size} bytes in {total_time:.1f}s")
    
    extract_target = target_dir / "Alphabets_extracted"
    extract_target.mkdir(parents=True, exist_ok=True)
    print(f"Extracting to {extract_target}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_target)
    print("Alphabets_full.zip extracted successfully!")
    
    # Remove zip to save disk space
    if zip_path.exists():
        zip_path.unlink()
        print("Cleaned up Alphabets_full.zip.")

if __name__ == "__main__":
    download_and_extract_alphabets()
