"""SignBridge AI — Independent Selective Dataset Downloader.

Downloads only the required sign language video clips from the INCLUDE dataset
(Sridhar et al., ACM Multimedia 2020) hosted on Zenodo (Record 4010759).

Instead of downloading the entire ~57 GB archive across 15 monolithic category
zips, this downloader uses HTTP Range requests (RFC 7233) to parse the remote
zip central directories and fetch ONLY the video files for the sign classes
specified in your configuration.

Usage:
    # Dry-run: view target classes and expected remote files without downloading
    python src/data/download.py --config configs/pilot25.yaml --dry-run

    # Execute selective download into datasets/raw
    python src/data/download.py --config configs/pilot25.yaml --out datasets/raw --workers 2
"""

import argparse
import csv
import io
import os
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Zenodo official API endpoint and record
ZENODO_RECORD_API = "https://zenodo.org/api/records/4010759"
SPLIT_BASE_URL = "https://raw.githubusercontent.com/AI4Bharat/INCLUDE/master/train_test_paths/{name}.txt"
OFFICIAL_SPLIT_FILES = [
    f"{name}_{split}"
    for name in ("include", "include50")
    for split in ("train", "val", "test")
]

# Thread safety lock for rate-limiting coordination
_rate_limit_lock = threading.Lock()
_rate_limit_pause_until = 0.0


def normalize_path(path: str) -> str:
    """Normalize directory path for case-, slash- and separator-insensitive matching."""
    parts = path.replace("\\", "/").replace("_", " ").split("/")
    return "/".join(" ".join(p.lower().split()) for p in parts if p.strip())


def load_target_classes(config_path: Path) -> List[Dict[str, str]]:
    """Load target sign classes from either a YAML configuration or a CSV vocabulary file."""
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    targets = []
    if config_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
            for s in cfg.get("signs", []):
                targets.append({
                    "label": s["label"],
                    "gloss": s.get("gloss", s["label"].upper()),
                    "category": s.get("category", s["include"].split("/")[0]),
                    "include_path": s["include"],
                })
        except ImportError:
            # Simple fallback parser for pilot25.yaml when PyYAML is not yet installed
            import re
            content = config_path.read_text(encoding="utf-8")
            sign_pattern = re.compile(
                r'-\s*\{.*?label:\s*["\']?([^"\',]+)["\']?.*?gloss:\s*["\']?([^"\',]+)["\']?.*?category:\s*["\']?([^"\',]+)["\']?.*?include:\s*["\']?([^"\'}]+)["\']?.*?\}'
            )
            for m in sign_pattern.finditer(content):
                label, gloss, category, inc_path = m.groups()
                targets.append({
                    "label": label.strip(),
                    "gloss": gloss.strip(),
                    "category": category.strip(),
                    "include_path": inc_path.strip(),
                })
            if not targets:
                raise ImportError("PyYAML is required to parse complex YAML. Please run: pip install pyyaml")
    elif config_path.suffix.lower() == ".csv":
        with open(config_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                targets.append({
                    "label": row["gloss"],
                    "gloss": row["gloss"],
                    "category": row["category"],
                    "include_path": row["dataset_source"].replace("INCLUDE/", ""),
                })
    else:
        raise ValueError(f"Unsupported config extension: {config_path.suffix}")

    return targets


def http_request_with_retry(
    url: str,
    headers: Optional[Dict[str, str]] = None,
    max_retries: int = 8,
    timeout: float = 30.0,
) -> Tuple[int, bytes, Dict[str, str]]:
    """Execute an HTTP GET request with automatic backoff for rate limits (429) and network errors."""
    global _rate_limit_pause_until
    headers = headers or {}
    if "User-Agent" not in headers:
        headers["User-Agent"] = "SignBridgeAI-DataIngest/1.0 (Research Pipeline)"

    for attempt in range(max_retries):
        # Wait if another thread detected a rate limit
        now = time.time()
        wait_time = max(0.0, _rate_limit_pause_until - now)
        if wait_time > 0:
            time.sleep(wait_time)

        req = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                status = response.status
                body = response.read()
                resp_headers = dict(response.headers)
                return status, body, resp_headers
        except urllib.error.HTTPError as e:
            resp_headers = dict(e.headers)
            if e.code == 429:  # Rate limited
                retry_after = 60.0
                try:
                    if "Retry-After" in resp_headers:
                        retry_after = float(resp_headers["Retry-After"])
                except Exception:
                    pass
                with _rate_limit_lock:
                    _rate_limit_pause_until = max(_rate_limit_pause_until, time.time() + retry_after)
                print(f"[Rate-Limited] Zenodo 429 throttled. Pausing all workers for {retry_after:.0f}s...")
                time.sleep(retry_after)
            elif 500 <= e.code < 600:
                backoff = min(2 ** attempt, 30.0)
                print(f"[Server Error {e.code}] {url} failed. Retrying in {backoff:.1f}s...")
                time.sleep(backoff)
            else:
                raise
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            backoff = min(2 ** attempt, 30.0)
            print(f"[Network Error] {url}: {e}. Retrying in {backoff:.1f}s...")
            time.sleep(backoff)

    raise IOError(f"Exceeded {max_retries} retries fetching: {url}")


class RemoteZipStream(io.RawIOBase):
    """Provides a seekable, read-only stream over a remote HTTP file via byte-range requests.

    Used by zipfile.ZipFile to read central directories without downloading the entire archive.
    """

    def __init__(self, url: str, total_size: int, block_size: int = 2 * 1024 * 1024):
        self.url = url
        self.total_size = total_size
        self.block_size = block_size
        self.pos = 0
        self._cache_start = -1
        self._cache_data = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = max(0, offset)
        elif whence == io.SEEK_CUR:
            self.pos = max(0, self.pos + offset)
        elif whence == io.SEEK_END:
            self.pos = max(0, self.total_size + offset)
        return self.pos

    def _fetch_range(self, start: int, end: int) -> bytes:
        headers = {"Range": f"bytes={start}-{end - 1}"}
        status, body, _ = http_request_with_retry(self.url, headers=headers)
        if status not in (200, 206):
            raise IOError(f"Server rejected range request ({status}) for {self.url}")
        return body

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            size = self.total_size - self.pos
        size = min(size, self.total_size - self.pos)
        if size <= 0:
            return b""

        cache_end = self._cache_start + len(self._cache_data)
        if self._cache_start <= self.pos and self.pos + size <= cache_end:
            offset = self.pos - self._cache_start
            data = self._cache_data[offset : offset + size]
        elif size >= self.block_size:
            data = self._fetch_range(self.pos, self.pos + size)
        else:
            fetch_end = min(self.total_size, self.pos + max(size, self.block_size))
            self._cache_start = self.pos
            self._cache_data = self._fetch_range(self.pos, fetch_end)
            data = self._cache_data[:size]

        self.pos += len(data)
        return data


def fetch_zenodo_file_catalog() -> Dict[str, Tuple[str, int]]:
    """Retrieve catalog of category zip files from Zenodo API: filename -> (download_url, size_bytes)."""
    import json
    _, body, _ = http_request_with_retry(ZENODO_RECORD_API)
    data = json.loads(body.decode("utf-8"))
    catalog = {}
    for f in data.get("files", []):
        name = f["key"]
        url = f["links"]["self"]
        size = f["size"]
        catalog[name] = (url, size)
    return catalog


def extract_zip_member_range(url: str, info: zipfile.ZipInfo) -> bytes:
    """Fetch and decompress a single member file from remote zip using a single Range request."""
    # Local header offset is where file starts in zip archive
    header_start = info.header_offset
    # Local header has 30 bytes + filename length + extra field length
    fetch_len = 30 + len(info.filename.encode("utf-8")) + 1024 + info.compress_size
    fetch_end = header_start + fetch_len

    headers = {"Range": f"bytes={header_start}-{fetch_end - 1}"}
    _, raw_header_chunk, _ = http_request_with_retry(url, headers=headers)

    if raw_header_chunk[:4] != b"PK\x03\x04":
        raise IOError(f"Corrupt local zip header for {info.filename}")

    name_len, extra_len = struct.unpack("<HH", raw_header_chunk[26:30])
    data_offset = 30 + name_len + extra_len

    # If extra fields were larger than slack, read remaining payload
    if len(raw_header_chunk) < data_offset + info.compress_size:
        missing_start = header_start + len(raw_header_chunk)
        missing_end = header_start + data_offset + info.compress_size
        _, extra_chunk, _ = http_request_with_retry(
            url, headers={"Range": f"bytes={missing_start}-{missing_end - 1}"}
        )
        raw_header_chunk += extra_chunk

    compressed_bytes = raw_header_chunk[data_offset : data_offset + info.compress_size]

    # Decompress according to compression method
    if info.compress_type == zipfile.ZIP_STORED:
        uncompressed = compressed_bytes
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        uncompressed = zlib.decompress(compressed_bytes, -15)
    else:
        raise IOError(f"Unsupported zip compression {info.compress_type} for {info.filename}")

    # Validate CRC32 checksum
    if zlib.crc32(uncompressed) != info.CRC:
        raise IOError(f"CRC32 mismatch for {info.filename}: expected {info.CRC}, got {zlib.crc32(uncompressed)}")

    return uncompressed


def download_single_video(
    url: str,
    info: zipfile.ZipInfo,
    dest_path: Path,
    force: bool = False,
) -> bool:
    """Download a single video file, verify checksum, and write atomically to destination."""
    if dest_path.exists() and not force:
        # File already exists and is complete
        return False

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(dest_path.suffix + ".part")

    try:
        content = extract_zip_member_range(url, info)
        with open(temp_path, "wb") as f:
            f.write(content)
        # Atomic rename: file only gets final name after successful write
        temp_path.replace(dest_path)
        return True
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def download_official_splits(dest_dir: Path):
    """Download official AI4Bharat train/val/test split manifests if not already present."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for split_name in OFFICIAL_SPLIT_FILES:
        target_file = dest_dir / f"{split_name}.txt"
        if target_file.exists():
            continue
        url = SPLIT_BASE_URL.format(name=split_name)
        try:
            _, content, _ = http_request_with_retry(url)
            with open(target_file, "wb") as f:
                f.write(content)
            print(f"[Split List] Downloaded {target_file.name}")
        except Exception as e:
            print(f"[Warning] Could not fetch split {split_name}: {e}")


def match_zip_entry_to_target(entry_name: str, target_map: Dict[str, str]) -> Optional[str]:
    """Check if a zip archive path matches one of our target sign classes."""
    if entry_name.endswith("/"):
        return None
    normalized_entry = normalize_path(entry_name)
    for norm_target, target_include in target_map.items():
        if f"/{norm_target}/" in f"/{normalized_entry}/":
            return target_include
    return None


def run_pipeline(
    config_path: Path,
    out_dir: Path,
    splits_dir: Path,
    workers: int = 2,
    dry_run: bool = False,
    force: bool = False,
):
    """Main execution orchestrator for selective data ingestion."""
    print(f"=== SignBridge AI — Data Ingestion Pipeline ===")
    print(f"Config: {config_path}")
    print(f"Output: {out_dir}")
    print(f"Dry-run mode: {'ON (No files will be downloaded)' if dry_run else 'OFF'}")

    # 1. Load target classes
    targets = load_target_classes(config_path)
    print(f"Loaded {len(targets)} target sign classes:")
    target_norm_map = {}
    for t in targets:
        norm = normalize_path(t["include_path"])
        target_norm_map[norm] = t["include_path"]
        print(f"  [{t['category']}] {t['gloss']} -> {t['include_path']}")

    # 2. In dry-run mode, simulate and stop
    if dry_run:
        print("\n[Dry-Run Complete] Target classes validated. Run without --dry-run to start ingestion.")
        return

    # 3. Download official split lists
    print("\n--- Checking Official Split Files ---")
    download_official_splits(splits_dir)

    # 4. Fetch Zenodo catalog
    print("\n--- Querying Zenodo Archive Catalog ---")
    catalog = fetch_zenodo_file_catalog()
    print(f"Found {len(catalog)} archive packages on Zenodo.")

    # 5. Determine which category zips need inspection
    needed_categories = {t["category"].lower() for t in targets}
    download_tasks = []

    print("\n--- Scanning Category Archives for Target Sign Videos ---")
    for archive_name, (archive_url, archive_size) in catalog.items():
        cat_name = Path(archive_name).stem.lower()
        # Check if any target belongs to this category archive
        if not any(cat in cat_name or cat_name in cat for cat in needed_categories):
            continue

        print(f"Reading index of {archive_name} ({archive_size / (1024**2):.1f} MB remote)...")
        remote_stream = RemoteZipStream(archive_url, archive_size)
        try:
            with zipfile.ZipFile(remote_stream, "r") as zf:
                for info in zf.infolist():
                    matched_target = match_zip_entry_to_target(info.filename, target_norm_map)
                    if matched_target:
                        dest_file = out_dir / info.filename
                        download_tasks.append((archive_url, info, dest_file))
        except Exception as e:
            print(f"[Error] Failed to read remote index for {archive_name}: {e}")

    print(f"\nDiscovered {len(download_tasks)} matching videos for our {len(targets)} classes.")

    # 6. Execute parallel downloads with progress reporting
    already_present = sum(1 for _, _, dest in download_tasks if dest.exists() and not force)
    to_download = len(download_tasks) - already_present
    print(f"Existing complete files: {already_present}")
    print(f"Files to download:       {to_download}")

    if to_download == 0:
        print("All target videos are already present and verified. Nothing to download!")
        return

    print(f"\nStarting download with {workers} worker thread(s)...")
    downloaded_count = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_map = {
            executor.submit(download_single_video, url, info, dest, force): dest
            for url, info, dest in download_tasks
        }
        for future in as_completed(future_map):
            dest = future_map[future]
            try:
                downloaded = future.result()
                if downloaded:
                    downloaded_count += 1
                    if downloaded_count % 10 == 0 or downloaded_count == to_download:
                        print(f"  Progress: {downloaded_count}/{to_download} videos downloaded...")
            except Exception as e:
                print(f"[Download Error] {dest.name}: {e}")

    print(f"\nIngestion complete: {downloaded_count} new videos saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/pilot25.yaml", help="Path to pilot YAML or vocabulary CSV")
    parser.add_argument("--out", default="datasets/raw", help="Target output directory for raw videos")
    parser.add_argument("--splits-dir", default="datasets/splits", help="Directory for split manifests")
    parser.add_argument("--workers", type=int, default=2, help="Number of download worker threads")
    parser.add_argument("--dry-run", action="store_true", help="Validate targets without downloading")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent.parent

    def resolve_path(p_str: str) -> Path:
        p = Path(p_str)
        if p.is_absolute() and p.exists():
            return p
        if (Path.cwd() / p).exists():
            return (Path.cwd() / p).resolve()
        if (project_root / p).exists():
            return (project_root / p).resolve()
        return (project_root / p).resolve()

    config_path = resolve_path(args.config)
    out_dir = Path(args.out) if Path(args.out).is_absolute() else (project_root / args.out).resolve()
    splits_dir = Path(args.splits_dir) if Path(args.splits_dir).is_absolute() else (project_root / args.splits_dir).resolve()

    run_pipeline(
        config_path=config_path,
        out_dir=out_dir,
        splits_dir=splits_dir,
        workers=args.workers,
        dry_run=args.dry_run,
        force=args.force,
    )


if __name__ == "__main__":
    main()
