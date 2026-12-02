import os
import sys
import time
import zipfile
import urllib.request
from pathlib import Path

def download_and_extract_islan():
    base_dir = Path("SignBridgeAI")
    raw_dir = base_dir / "datasets" / "raw" / "phase2_alphabet"
    target_dir = raw_dir / "core" / "islan"
    target_dir.mkdir(parents=True, exist_ok=True)
    
    zip_path = raw_dir / "islan_archive.zip"
    url = "https://data.mendeley.com/public-api/zip/rc349j45m5/download/1"
    
    print(f"Connecting to {url}...")
    req = urllib.request.Request(url, headers={"User-Agent": "SignBridgeAI-Downloader/1.0"})
    
    start_time = time.time()
    with urllib.request.urlopen(req) as response:
        total_size = int(response.headers.get("Content-Length", 0))
        print(f"Total size: {total_size} bytes ({round(total_size / (1024*1024), 2)} MB)")
        
        downloaded = 0
        chunk_size = 1024 * 1024 * 2 # 2MB chunks
        last_log = time.time()
        
        with open(zip_path, "wb") as out_file:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                out_file.write(chunk)
                downloaded += len(chunk)
                if time.time() - last_log > 3.0:
                    percent = (downloaded / total_size) * 100 if total_size else 0
                    mb = downloaded / (1024 * 1024)
                    speed = mb / (time.time() - start_time)
                    print(f"Downloaded {mb:.1f} MB ({percent:.1f}%) at {speed:.2f} MB/s...")
                    last_log = time.time()
                    
    total_time = time.time() - start_time
    print(f"Download complete: {zip_path.stat().st_size} bytes in {total_time:.1f}s")
    
    # Extract outer archive
    print(f"Extracting outer archive {zip_path} to {target_dir}...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
        print("Outer archive extracted successfully.")
        
    # Check for inner zip archives and extract them
    for inner_zip in target_dir.glob("*.zip"):
        print(f"Extracting inner archive {inner_zip.name}...")
        sub_extract_dir = target_dir / inner_zip.stem
        sub_extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(inner_zip, "r") as izf:
            izf.extractall(sub_extract_dir)
        print(f"Extracted {inner_zip.name}.")
        
    # Clean up outer zip to save disk space
    if zip_path.exists():
        zip_path.unlink()
        print("Cleaned up temporary archive file.")
        
    # Also link/copy dynamic videos to dynamic/islan_dynamic
    dynamic_dir = raw_dir / "dynamic" / "islan_dynamic"
    dynamic_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["*.mp4", "*.MOV", "*.avi"]:
        for vid in target_dir.rglob(ext):
            dest = dynamic_dir / vid.name
            if not dest.exists():
                with open(vid, "rb") as sf, open(dest, "wb") as df:
                    df.write(sf.read())
                print(f"Copied dynamic video {vid.name} to {dynamic_dir}")
                
    print("ALL ISLAN ASSETS EXTRACTED AND READY ON DISK.")

if __name__ == "__main__":
    download_and_extract_islan()
