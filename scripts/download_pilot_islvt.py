"""SignBridge AI — Download and verify pilot ISLVT videos."""

import json
import requests
from pathlib import Path
import cv2

project_root = Path(__file__).resolve().parent.parent
raw_dir = project_root / "datasets" / "raw" / "islvt"
raw_dir.mkdir(parents=True, exist_ok=True)

with open(project_root / "logs" / "mendeley_98mzk82wbb_metadata.json", encoding="utf-8") as f:
    data = json.load(f)

# Find the 10 target files (5 pairs)
target_names = [
    "1 hello you how .MOV",
    "1 hello you how 2 .MOV",
    "8 aunty plants water .MOV",
    "8 aunty plants water  (2).MOV",
    "10 granfather sick .MOV",
    "10 granfather sick  (2).MOV",
    "14 baby cute .MOV",
    "14 baby cute  (2).MOV",
    "75 sleep well .MOV",
    "75 sleep well  (2).MOV",
]

file_map = {f["filename"]: f for f in data["files"]}

downloaded_files = []
headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}

print(f"=== DOWNLOADING PILOT ISLVT VIDEOS ({len(target_names)} files) ===")
for name in target_names:
    if name not in file_map:
        print(f"Missing from metadata: {name}")
        continue
    f_info = file_map[name]
    dl_url = f_info["content_details"]["download_url"]
    out_path = raw_dir / name
    
    if out_path.exists() and out_path.stat().st_size == f_info["size"]:
        print(f"Already downloaded: {name} ({out_path.stat().st_size / (1024*1024):.2f} MB)")
    else:
        print(f"Downloading {name} ({f_info['size'] / (1024*1024):.2f} MB)...")
        r = requests.get(dl_url, headers=headers, stream=True, timeout=30)
        with open(out_path, "wb") as f_out:
            for chunk in r.iter_content(chunk_size=1024*1024):
                if chunk:
                    f_out.write(chunk)
        print(f"  Finished: {name} -> {out_path.stat().st_size} bytes")

    # Verify integrity with OpenCV
    cap = cv2.VideoCapture(str(out_path))
    if not cap.isOpened():
        print(f"  [ERROR] OpenCV could not open {name}!")
        continue
    fc = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = fc / fps if fps > 0 else 0
    cap.release()
    print(f"  [VERIFIED] {name} -> {w}x{h} @ {fps:.1f} fps | {fc} frames ({dur:.2f}s)")
    
    downloaded_files.append({
        "filename": name,
        "path": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "width": w,
        "height": h,
        "fps": fps,
        "frame_count": fc,
        "duration_sec": dur,
    })

summary_out = project_root / "logs" / "pilot_islvt_verification.json"
summary_out.write_text(json.dumps(downloaded_files, indent=2), encoding="utf-8")
print(f"\nVerification summary saved to: {summary_out}")
