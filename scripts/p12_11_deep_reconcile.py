import json
import csv
import os
from pathlib import Path
from collections import Counter

ROOT = Path(r"c:\Users\shivam\SignBridgeAI-Workspace\SignBridgeAI")
audit_path = ROOT / "logs" / "p12_11_dataset_feasibility_audit.json"
audit = json.loads(audit_path.read_text(encoding="utf-8"))

out = {}

# 1. Local ISLVT Mendeley metadata & title/license/DOI
mendeley_meta = json.loads((ROOT / "logs" / "mendeley_98mzk82wbb_metadata.json").read_text(encoding="utf-8"))
out["islvt_mendeley_keys"] = list(mendeley_meta.keys())
out["islvt_mendeley_summary"] = {
    k: mendeley_meta.get(k)
    for k in ["id", "name", "title", "doi", "publish_date", "version", "license", "description", "contributors", "authors"]
    if k in mendeley_meta
}
out["audit_local_islvt_keys"] = {
    k: (len(v) if isinstance(v, (list, dict)) else v)
    for k, v in audit.get("local_islvt", {}).items()
}
out["audit_local_islvt_mendeley"] = audit.get("local_islvt", {}).get("mendeley_metadata")

# 2. Check existing conversational master manifest & pilot manifests
conv_meta_dir = ROOT / "datasets" / "metadata" / "conversational"
if conv_meta_dir.exists():
    out["conv_metadata_files"] = [p.name for p in sorted(conv_meta_dir.iterdir())]
    master_csv = conv_meta_dir / "conversational_master_manifest.csv"
    if master_csv.exists():
        with master_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        out["master_manifest_rows"] = len(rows)
        out["master_manifest_cols"] = list(rows[0].keys()) if rows else []
        out["master_by_dataset"] = dict(Counter(r.get("dataset", r.get("source", "")) for r in rows))
        csltr_rows = [r for r in rows if "csltr" in str(r).lower()]
        out["master_csltr_split_counts"] = dict(Counter(r.get("split", "") for r in csltr_rows))
        out["master_csltr_signers"] = dict(Counter(r.get("signer_id", r.get("signer", "")) for r in csltr_rows))
        out["master_csltr_sentences"] = len(set(r.get("sentence", r.get("text", "")) for r in csltr_rows))

# 3. Check ISL-CSLTR discrepant 24 MP4s & archive_file_index_zip64 details
idx_path = ROOT / "logs" / "archive_file_index_zip64.json"
if idx_path.exists():
    idx_data = json.loads(idx_path.read_text(encoding="utf-8"))
    entries = idx_data if isinstance(idx_data, list) else idx_data.get("entries", idx_data.get("files", []))
    mp4s = [e for e in entries if str(e.get("filename", e.get("name", ""))).lower().endswith(".mp4")]
    discrepant_targets = [
        "he would be coming today",
        "i dont agree",
        "no need to worry dont worry",
        "now onwards he will never hurt you",
        "serve the food",
        "do you need something",
        "nice to meet you",
        "where are you from",
    ]
    disc_info = {}
    for t in discrepant_targets:
        matches = [
            {
                "name": e.get("filename", e.get("name", "")),
                "size": e.get("file_size", e.get("size")),
            }
            for e in mp4s
            if t in str(e.get("filename", e.get("name", ""))).lower()
        ]
        disc_info[t] = matches
    out["csltr_discrepant_mp4_details"] = disc_info

# 4. Check P12.5 logs for why 24 MP4s were skipped / discrepant
p12_5_logs = sorted(p.name for p in (ROOT / "logs").glob("p12_5*"))
out["p12_5_logs"] = p12_5_logs
for lp in p12_5_logs:
    if lp.endswith(".json"):
        data = json.loads((ROOT / "logs" / lp).read_text(encoding="utf-8"))
        out[f"log_{lp}_keys"] = list(data.keys()) if isinstance(data, dict) else f"list({len(data)})"
        if isinstance(data, dict):
            for k in ["summary", "csltr_summary", "skipped_details", "excluded", "unmatched", "totals"]:
                if k in data:
                    out[f"log_{lp}_{k}"] = data[k]

# 5. Check continuous_isl manifests & overlap with local ISL-FS / ISL-FS-Dense
cont_dir = ROOT / "datasets" / "continuous_isl"
if cont_dir.exists():
    out["continuous_isl_contents"] = [p.name for p in sorted(cont_dir.iterdir())]
    m5k = cont_dir / "manifest_5k.csv"
    if m5k.exists():
        with m5k.open(encoding="utf-8", newline="") as f:
            m5k_rows = list(csv.DictReader(f))
        out["manifest_5k_rows"] = len(m5k_rows)
        out["manifest_5k_cols"] = list(m5k_rows[0].keys()) if m5k_rows else []
        local_vids = set(r.get("video_ref", "") for r in m5k_rows if r.get("video_ref"))
        out["manifest_5k_unique_video_refs"] = len(local_vids)
    else:
        local_vids = set()
    mp477 = ROOT / "datasets" / "metadata" / "isltranslate_isign" / "manifest_pilot_authoritative_477.csv"
    if not mp477.exists():
        # check anywhere under datasets/metadata
        found = list((ROOT / "datasets").rglob("*477*.csv"))
        mp477 = found[0] if found else None
    if mp477 and mp477.exists():
        with mp477.open(encoding="utf-8", newline="") as f:
            r477 = list(csv.DictReader(f))
        out["manifest_477_path"] = str(mp477.relative_to(ROOT))
        out["manifest_477_rows"] = len(r477)
        out["manifest_477_cols"] = list(r477[0].keys()) if r477 else []
else:
    local_vids = set()

# Compare local manifest_5k video_refs with ISL-FS from audit
islfs_audit = audit.get("external_isl_fs", {})
out["external_isl_fs_keys"] = list(islfs_audit.keys())
out["external_isl_fs_summary"] = {
    k: v for k, v in islfs_audit.items() if k != "sample_rows"
}

# Check P12.10 audit / isolated datasets under datasets/
ds_subdirs = {}
for p in sorted((ROOT / "datasets").iterdir()):
    if p.is_dir():
        total_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        file_count = sum(1 for f in p.rglob("*") if f.is_file())
        ds_subdirs[p.name] = {"files": file_count, "gb": round(total_bytes / (1024**3), 4), "mb": round(total_bytes / (1024**2), 2)}
out["datasets_disk_usage"] = ds_subdirs

# Check P12.10 log summary if present
p12_10_logs = sorted(p.name for p in (ROOT / "logs").glob("p12_10*"))
out["p12_10_logs"] = p12_10_logs

# Check local disk free space
import shutil
total, used, free = shutil.disk_usage(str(ROOT))
out["local_disk_gb"] = {
    "total": round(total / (1024**3), 2),
    "used": round(used / (1024**3), 2),
    "free": round(free / (1024**3), 2),
}

out_path = ROOT / "logs" / "p12_11_deep_reconcile.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", out_path)
