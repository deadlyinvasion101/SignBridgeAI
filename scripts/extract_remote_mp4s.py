import urllib.request
import zipfile
import io
import os
from pathlib import Path

class HTTPRangeReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Range": "bytes=0-10"})
        with urllib.request.urlopen(req) as resp:
            cr = resp.headers.get("Content-Range")
            self._size = int(cr.split("/")[-1])
        self._pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        return self._pos

    def tell(self):
        return self._pos

    def readinto(self, b):
        if self._pos >= self._size:
            return 0
        end = min(self._pos + len(b) - 1, self._size - 1)
        req = urllib.request.Request(self.url, headers={"User-Agent": "Mozilla/5.0", "Range": f"bytes={self._pos}-{end}"})
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        b[:len(data)] = data
        self._pos += len(data)
        return len(data)

url = "https://data.mendeley.com/public-files/datasets/rc349j45m5/files/5bba025c-6e16-4287-b6eb-4db066b17c31/file_downloaded"
print("Mounting remote HTTP ZIP reader for Multi-Signers.zip (1.40 GB)...")
reader = io.BufferedReader(HTTPRangeReader(url))
zf = zipfile.ZipFile(reader, "r")
names = zf.namelist()
print(f"Total entries in Multi-Signers.zip: {len(names)}")

mp4_names = [n for n in names if n.lower().endswith(".mp4")]
print(f"Found {len(mp4_names)} MP4 videos:")
for n in mp4_names:
    print(" ", n)

dest_dir = Path("SignBridgeAI/datasets/raw/phase2_alphabet/dynamic/islan_dynamic")
dest_dir.mkdir(parents=True, exist_ok=True)

for n in mp4_names:
    filename = Path(n).name
    out_file = dest_dir / filename
    print(f"Extracting {n} -> {out_file}...")
    with zf.open(n) as sf, open(out_file, "wb") as df:
        df.write(sf.read())
    print(f"Saved {filename} ({out_file.stat().st_size} bytes).")

print("ALL MP4 VIDEOS EXTRACTED SUCCESSFULLY.")
