"""SignBridge AI — Phase 12.10 Isolated Dataset Audit & Selective Zenodo Fetcher.

Inspects all local isolated assets (Pilot25, INCLUDE-50 splits, INCLUDE-263 splits),
reconciles extension variations (.MOV vs .MP4) by path stem against official splits,
enforces explicit verified gloss mappings to the 275-token Stage A vocabulary,
and selectively downloads ONLY the missing Stage-A-shared INCLUDE-263 classes from
Zenodo (record 4010759, CC BY 4.0) into datasets/raw_include_p12_10/ via
keep-alive HTTP Range requests with CRC32 integrity verification.
"""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import struct
import sys
import threading
import time
import zipfile
import zlib
import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational.p12_10_pretraining import (
    parse_include_folder_raw_label,
    resolve_stage_a_gloss_mapping,
)

SPLITS_DIR = PROJECT_ROOT / "datasets" / "splits"
RAW_PILOT_DIR = PROJECT_ROOT / "datasets" / "raw"
RAW_FETCH_DIR = PROJECT_ROOT / "datasets" / "raw_include_p12_10"
LOGS_DIR = PROJECT_ROOT / "logs"
VOCAB_PATH = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_gloss_vocab.json"
MANIFEST_PILOT_PATH = PROJECT_ROOT / "datasets" / "metadata" / "manifest.csv"

ZENODO_API_URL = "https://zenodo.org/api/records/4010759"
_pause_lock = threading.Lock()
_pause_until = 0.0
_thread_local = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _thread_local.session = sess
    return _thread_local.session


def normalize_zip_key(path: str) -> str:
    parts = path.replace("\\", "/").replace("_", " ").split("/")
    return "/".join(" ".join(p.lower().split()) for p in parts if p.strip())


def stem_key(path: str) -> str:
    norm = normalize_zip_key(path)
    p = Path(norm)
    return str(p.with_suffix("")).replace("\\", "/")


def load_split_entries(prefix: str) -> dict:
    out = {}
    for sp in ["train", "val", "test"]:
        p = SPLITS_DIR / f"{prefix}_{sp}.txt"
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip().replace("\\", "/")
            if line:
                out[line] = sp
    return out


def http_get_bytes(url: str, headers: dict = None, retries: int = 8) -> bytes:
    global _pause_until
    last_err = None
    sess = get_session()
    for attempt in range(retries):
        sleep_s = max(0.0, _pause_until - time.time())
        if sleep_s > 0:
            time.sleep(sleep_s)
        try:
            resp = sess.get(url, headers=headers or {}, timeout=90)
            if resp.status_code in (200, 206):
                return resp.content
            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", "45"))
                with _pause_lock:
                    _pause_until = max(_pause_until, time.time() + wait)
                print(f"  [429 rate-limit] pausing {wait:.0f}s ...", flush=True)
                continue
            if resp.status_code >= 500:
                time.sleep(min(2 ** attempt, 30))
                continue
            resp.raise_for_status()
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 30))
    raise RuntimeError(f"Failed GET {url}: {last_err}")


class HttpRangeReader:
    """Seekable HTTP Range reader matching reference/scripts/download_include.py."""

    def __init__(self, url: str, size: int, block: int = 1 << 20):
        self.url = url
        self.size = size
        self.block = block
        self.pos = 0
        self._cache_start = -1
        self._cache = b""

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence == 0:
            self.pos = max(0, offset)
        elif whence == 1:
            self.pos = max(0, self.pos + offset)
        elif whence == 2:
            self.pos = max(0, self.size + offset)
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        end = min(end, self.size)
        return http_get_bytes(self.url, headers={"Range": f"bytes={start}-{end - 1}"})

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        cache_end = self._cache_start + len(self._cache)
        if self._cache_start <= self.pos and self.pos + n <= cache_end:
            off = self.pos - self._cache_start
            out = self._cache[off : off + n]
        elif n >= self.block:
            out = self._fetch(self.pos, self.pos + n)
        else:
            end = min(self.size, self.pos + max(n, self.block))
            self._cache = self._fetch(self.pos, end)
            self._cache_start = self.pos
            out = self._cache[:n]
        self.pos += len(out)
        return out

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def fetch_zip_member(url: str, info: zipfile.ZipInfo) -> bytes:
    start = info.header_offset
    end = start + 30 + len(info.filename.encode("utf-8")) + 1024 + info.compress_size
    data = http_get_bytes(url, headers={"Range": f"bytes={start}-{end - 1}"})
    if data[:4] != b"PK\x03\x04":
        raise IOError(f"Bad zip local header for {info.filename}")
    name_len, extra_len = struct.unpack("<HH", data[26:30])
    offset = 30 + name_len + extra_len
    if len(data) < offset + info.compress_size:
        extra_start = start + len(data)
        extra_end = start + offset + info.compress_size
        data += http_get_bytes(url, headers={"Range": f"bytes={extra_start}-{extra_end - 1}"})
    payload = data[offset : offset + info.compress_size]
    if info.compress_type == zipfile.ZIP_STORED:
        content = payload
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        content = zlib.decompress(payload, -15)
    else:
        raise IOError(f"Unsupported zip compression {info.compress_type}")
    if zlib.crc32(content) != info.CRC:
        raise IOError(f"CRC32 mismatch for {info.filename}")
    return content


def run_audit_and_fetch(fetch_remote: bool = True, workers: int = 6):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_FETCH_DIR.mkdir(parents=True, exist_ok=True)

    vocab_data = json.loads(VOCAB_PATH.read_text(encoding="utf-8"))
    stage_a_tokens = set(vocab_data["stoi"].keys()) - {"<BLANK>"}

    inc263 = load_split_entries("include")
    inc50 = load_split_entries("include50")
    pilot_df = pd.read_csv(MANIFEST_PILOT_PATH)

    # Index actual local files in Pilot25 by stem so .MOV vs .MP4 reconciles cleanly
    pilot_files = set()
    pilot_stems = set()
    for cat in ["Adjectives", "Greetings", "Jobs", "People", "Places", "Pronouns"]:
        cdir = RAW_PILOT_DIR / cat
        if cdir.exists():
            for p in cdir.rglob("*"):
                if p.is_file():
                    rel = str(p.relative_to(RAW_PILOT_DIR)).replace("\\", "/")
                    pilot_files.add(rel)
                    pilot_stems.add(stem_key(rel))

    inc263_stems_disk = sum(1 for k in inc263 if stem_key(k) in pilot_stems)
    inc50_stems_disk = sum(1 for k in inc50 if stem_key(k) in pilot_stems)

    folder_entries = defaultdict(list)
    for rel_path, sp in sorted(inc263.items()):
        base = "/".join(rel_path.split("/")[:2])
        folder_entries[base].append((rel_path, sp))

    class_catalog = []
    shared_folders_to_fetch = set()
    for base, items in sorted(folder_entries.items()):
        raw_lbl = parse_include_folder_raw_label(base)
        canon_gloss, note = resolve_stage_a_gloss_mapping(base, stage_a_tokens)
        in_pilot_disk = sum(1 for rp, _ in items if stem_key(rp) in pilot_stems)
        split_counts = Counter(sp for _, sp in items)
        is_shared = canon_gloss is not None
        if is_shared and in_pilot_disk == 0:
            shared_folders_to_fetch.add(base)

        class_catalog.append({
            "folder_rel": base,
            "category": base.split("/")[0],
            "raw_label": raw_lbl,
            "canonical_stage_a_gloss": canon_gloss,
            "mapping_note": note,
            "is_shared_with_stage_a": is_shared,
            "official_total": len(items),
            "official_splits": dict(split_counts),
            "on_pilot_raw_disk": in_pilot_disk,
            "on_fetch_disk": 0,
        })

    print("=" * 72)
    print("Phase 12.10 Isolated Dataset Availability Audit (Pre-Fetch, Stem-Reconciled)")
    print("=" * 72)
    print(f"Pilot25 actual files in datasets/raw/: {len(pilot_files)} (manifest rows: {len(pilot_df)})")
    print(f"INCLUDE-50 split metadata:  {len(inc50)} videos | locally present pre-fetch: {inc50_stems_disk}")
    print(f"INCLUDE-263 split metadata: {len(inc263)} videos ({len(folder_entries)} classes) | locally present pre-fetch: {inc263_stems_disk}")
    shared_classes = [c for c in class_catalog if c["is_shared_with_stage_a"]]
    print(f"Verified Stage-A shared INCLUDE classes: {len(shared_classes)} ({sum(c['official_total'] for c in shared_classes)} videos)")
    print(f"Missing shared folders queued for Zenodo fetch: {len(shared_folders_to_fetch)} folders")

    fetch_summary = {"requested": False, "downloaded": 0, "skipped_existing": 0, "failed": []}
    if fetch_remote and shared_folders_to_fetch:
        fetch_summary["requested"] = True
        rec = json.loads(http_get_bytes(ZENODO_API_URL).decode("utf-8"))
        files = {f["key"]: (f["links"]["self"], f["size"]) for f in rec["files"] if f["key"].endswith(".zip")}
        wanted_cats = {normalize_zip_key(f.split("/")[0]) for f in shared_folders_to_fetch}
        zips_to_scan = sorted(k for k in files if normalize_zip_key(k.rsplit("_", 1)[0]) in wanted_cats)

        # Stem-key map -> canonical relative folder/path preserving zip filename extension (.MOV vs .MP4)
        wanted_stem_to_canon = {}
        for base in shared_folders_to_fetch:
            for rp, _ in folder_entries[base]:
                wanted_stem_to_canon[stem_key(rp)] = rp

        # Index already downloaded files in RAW_FETCH_DIR by stem
        existing_fetch_stems = {}
        for p in RAW_FETCH_DIR.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".mov", ".mp4"):
                rel = str(p.relative_to(RAW_FETCH_DIR)).replace("\\", "/")
                existing_fetch_stems[stem_key(rel)] = p

        tasks = []
        matched_stems = set()
        for zk in zips_to_scan:
            url, size = files[zk]
            reader = HttpRangeReader(url, size)
            with zipfile.ZipFile(reader) as zf:
                matched = 0
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    zip_fn = info.filename.replace("\\", "/")
                    zip_stem = stem_key(zip_fn)
                    # Try exact stem or trailing stem after optional archive root prefix
                    hit_stem = None
                    if zip_stem in wanted_stem_to_canon:
                        hit_stem = zip_stem
                    else:
                        parts = zip_stem.split("/")
                        for idx in range(1, len(parts)):
                            sub = "/".join(parts[idx:])
                            if sub in wanted_stem_to_canon:
                                hit_stem = sub
                                break
                    if hit_stem is None or hit_stem in matched_stems:
                        continue
                    matched_stems.add(hit_stem)
                    matched += 1
                    canon_rp = wanted_stem_to_canon[hit_stem]
                    actual_ext = Path(zip_fn).suffix
                    dest = RAW_FETCH_DIR / Path(canon_rp).with_suffix(actual_ext)

                    existing_p = existing_fetch_stems.get(hit_stem)
                    if existing_p is not None and existing_p.exists() and existing_p.stat().st_size == info.file_size:
                        fetch_summary["skipped_existing"] += 1
                    else:
                        tasks.append((url, info, dest))
                print(f"  Scanned {zk:32s}: matched={matched}, queued={len(tasks)} (skipped={fetch_summary['skipped_existing']})", flush=True)

        print(f"\nDownloading {len(tasks)} remaining remote shared INCLUDE videos (already cached={fetch_summary['skipped_existing']}, workers={workers}) ...", flush=True)
        total_bytes = sum(m.compress_size for _, m, _ in tasks)
        print(f"  Estimated transfer size: {total_bytes / 1e9:.2f} GB", flush=True)
        t0 = time.time()
        done_bytes = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {}
            for url, info, dest in tasks:
                def _job(u=url, inf=info, d=dest):
                    d.parent.mkdir(parents=True, exist_ok=True)
                    tmp = d.with_suffix(d.suffix + ".part")
                    raw_bytes = fetch_zip_member(u, inf)
                    tmp.write_bytes(raw_bytes)
                    tmp.replace(d)
                    return len(raw_bytes)
                futs[pool.submit(_job)] = (info, dest)

            for idx, fut in enumerate(as_completed(futs), 1):
                info, dest = futs[fut]
                try:
                    nbytes = fut.result()
                    fetch_summary["downloaded"] += 1
                    done_bytes += nbytes
                    if idx % 10 == 0 or idx == len(tasks):
                        rate = done_bytes / max(time.time() - t0, 1e-3) / 1e6
                        eta_min = ((total_bytes - done_bytes) / max(done_bytes / max(time.time() - t0, 1e-3), 1.0)) / 60.0
                        print(
                            f"  [{idx}/{len(tasks)}] {dest.relative_to(RAW_FETCH_DIR)} | "
                            f"{done_bytes/1e9:.2f}/{total_bytes/1e9:.2f} GB ({rate:.1f} MB/s, ~{eta_min:.1f}m left)",
                            flush=True,
                        )
                except Exception as e:
                    fetch_summary["failed"].append({"dest": str(dest), "error": str(e)})
                    print(f"  FAILED {dest}: {e}", flush=True)

    # Post-fetch stem count check
    fetch_stems = set()
    for p in RAW_FETCH_DIR.rglob("*"):
        if p.is_file() and p.suffix.lower() in (".mov", ".mp4"):
            fetch_stems.add(stem_key(str(p.relative_to(RAW_FETCH_DIR)).replace("\\", "/")))

    for c in class_catalog:
        base = c["folder_rel"]
        items = folder_entries[base]
        c["on_fetch_disk"] = sum(1 for rp, _ in items if stem_key(rp) in fetch_stems)
        c["usable_local_count"] = c["on_pilot_raw_disk"] + c["on_fetch_disk"]

    audit = {
        "license_metadata": {
            "dataset": "INCLUDE / INCLUDE-50 / Pilot25",
            "license": "CC BY 4.0",
            "zenodo_record": "https://zenodo.org/records/4010759",
            "signer_id_annotated": False,
            "signer_note": "INCLUDE documents 7 deaf student signers (Chennai), without per-video signer IDs; splits are video-disjoint, not signer-disjoint.",
        },
        "catalog_vs_local_summary": {
            "pilot25_raw_files_on_disk": len(pilot_files),
            "pilot25_manifest_rows": len(pilot_df),
            "pilot25_stem_reconciled_to_official_include": inc263_stems_disk,
            "include50_split_entries": len(inc50),
            "include50_pre_fetch_local": inc50_stems_disk,
            "include263_split_entries": len(inc263),
            "include263_pre_fetch_local": inc263_stems_disk,
            "verified_stage_a_shared_classes": len(shared_classes),
            "verified_stage_a_shared_videos_catalogued": sum(c["official_total"] for c in shared_classes),
            "verified_stage_a_shared_videos_usable_post_fetch": sum(c["usable_local_count"] for c in shared_classes),
        },
        "fetch_summary": fetch_summary,
        "class_catalog": class_catalog,
    }
    out_path = LOGS_DIR / "p12_10_isolated_dataset_audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\nSaved audit -> {out_path}")
    print("Usable shared videos post-fetch:", audit["catalog_vs_local_summary"]["verified_stage_a_shared_videos_usable_post_fetch"])
    if fetch_summary["failed"]:
        print(f"WARNING: {len(fetch_summary['failed'])} downloads failed!")
        sys.exit(1)


if __name__ == "__main__":
    run_audit_and_fetch(fetch_remote=True, workers=6)
