import io
import urllib.request
import zipfile

class RemoteZipReader(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Range": "bytes=0-10"
            }
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            cr = resp.headers.get("Content-Range")
            if not cr:
                raise ValueError("Server does not support HTTP Range requests")
            # bytes 0-10/total_size
            self.total_size = int(cr.split("/")[-1])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.total_size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        if size == 0:
            return b""
        if size < 0 or self.pos + size > self.total_size:
            size = self.total_size - self.pos
        if size <= 0:
            return b""
        
        req = urllib.request.Request(
            self.url,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
                "Range": f"bytes={self.pos}-{self.pos + size - 1}"
            }
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = resp.read()
        self.pos += len(data)
        return data

datasets = [
    ("Dataset A (ISLAN)", "https://data.mendeley.com/public-api/zip/rc349j45m5/download/1"),
    ("Dataset B (Static ISL)", "https://data.mendeley.com/public-api/zip/7tsw22y96w/download/1"),
    ("Dataset C (Multimodal)", "https://data.mendeley.com/public-api/zip/2tj6c7pzfk/download/2"),
]

for name, url in datasets:
    print(f"\n==================== Inspecting {name} ====================")
    try:
        remote_file = RemoteZipReader(url)
        print(f"Total remote size: {remote_file.total_size / (1024**2):.2f} MB")
        zf = zipfile.ZipFile(remote_file)
        namelist = zf.namelist()
        print(f"Total entries in zip: {len(namelist)}")
        print("Sample entries:")
        for n in namelist[:20]:
            print("  -", n)
        if len(namelist) > 20:
            print("  ... and", len(namelist) - 20, "more files")
    except Exception as e:
        print(f"Failed to read {name} zip directory: {e}")
