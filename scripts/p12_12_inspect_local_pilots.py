import csv
import io
import json
from collections import Counter, defaultdict
from pathlib import Path
import requests

R = Path(r"c:\Users\shivam\SignBridgeAI-Workspace\SignBridgeAI")
out = {}

# 1. Inspect manifest_5k.csv and manifest_pilot_authoritative_477.csv
with open(R / "datasets/continuous_isl/manifest_5k.csv", encoding="utf-8") as f:
    m5 = list(csv.DictReader(f))
with open(R / "datasets/continuous_isl/manifest_pilot_authoritative_477.csv", encoding="utf-8") as f:
    m477 = list(csv.DictReader(f))
with open(R / "datasets/metadata/isltranslate_isign/annotations.csv", encoding="utf-8") as f:
    ann = list(csv.DictReader(f))

ann_by_id = {r["id"]: r for r in ann}
processed_dir = R / "datasets/continuous_isl/processed"
poses_dir = R / "datasets/continuous_isl/poses"

def strip_yt_base(vref: str) -> str:
    # Handle dictionary/example suffixes like _w, _d, _e2, _e3, _e4 if length > 11
    if len(vref) > 11 and vref[11] == "_":
        return vref[:11]
    return vref

# Audit m477
m477_vrefs = Counter(r["video_ref"] for r in m477)
m477_yt_bases = Counter(strip_yt_base(r["video_ref"]) for r in m477)
m477_pose_exists = sum(1 for r in m477 if (R / "datasets/continuous_isl/poses" / f"{r['id']}.pose").exists() or (r.get("local_pose_file") and Path(r["local_pose_file"]).exists()))
m477_npy_exists = sum(1 for r in m477 if (processed_dir / f"{r['id']}.npy").exists())
m477_video_file_nonempty = sum(1 for r in m477 if str(r.get("video_file", "")).strip() != "")

# Check overlaps between m477 and m5
m477_ids = set(r["id"] for r in m477)
m5_ids = set(r["id"] for r in m5)
m477_in_m5_by_id = len(m477_ids & m5_ids)
m477_vref_set = set(r["video_ref"] for r in m477)
m5_vref_set = set(r["video_ref"] for r in m5)

# Check split consistency per video_ref in m477 and m5
vref_splits_477 = defaultdict(set)
for r in m477:
    vref_splits_477[r["video_ref"]].add(r["split"])
cross_split_vrefs_477 = {k: sorted(v) for k, v in vref_splits_477.items() if len(v) > 1}

vref_splits_5k = defaultdict(set)
for r in m5:
    vref_splits_5k[r["video_ref"]].add(r["split"])
cross_split_vrefs_5k = {k: sorted(v) for k, v in vref_splits_5k.items() if len(v) > 1}

# Check duplicate text or id collisions inside m477
text_counts_477 = Counter(r["text"].strip().lower() for r in m477)
dup_texts_477 = {k: v for k, v in text_counts_477.items() if v > 1}

# Check oEmbed availability (metadata check only, no video download) on all unique YT bases in m477
yt_status_477 = {}
for base_id in sorted(m477_yt_bases.keys()):
    try:
        resp = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={base_id}", "format": "json"},
            timeout=6,
        )
        yt_status_477[base_id] = {
            "status_code": resp.status_code,
            "accessible": resp.status_code == 200,
            "title": resp.json().get("title") if resp.status_code == 200 else None,
            "author_name": resp.json().get("author_name") if resp.status_code == 200 else None,
        }
    except Exception as exc:
        yt_status_477[base_id] = {"status_code": None, "accessible": False, "error": str(exc)}

out["manifest_477_audit"] = {
    "total_rows": len(m477),
    "splits": dict(Counter(r["split"] for r in m477)),
    "unique_video_refs": len(m477_vrefs),
    "unique_yt_base_ids": len(m477_yt_bases),
    "video_ref_counts": dict(m477_vrefs),
    "pose_files_present": m477_pose_exists,
    "npy_300d_files_present": m477_npy_exists,
    "local_raw_video_files_present": m477_video_file_nonempty,
    "overlap_ids_with_m5k": m477_in_m5_by_id,
    "overlap_vrefs_with_m5k": len(m477_vref_set & m5_vref_set),
    "cross_split_video_refs": cross_split_vrefs_477,
    "duplicate_texts_count": len(dup_texts_477),
    "duplicate_texts_sample": list(dup_texts_477.items())[:10],
    "youtube_oembed_availability": yt_status_477,
    "n_frames_stats": {
        "min": min(int(r["n_frames"]) for r in m477),
        "max": max(int(r["n_frames"]) for r in m477),
        "mean": round(sum(int(r["n_frames"]) for r in m477) / len(m477), 2),
    },
    "fps_counts": dict(Counter(r["fps"] for r in m477)),
}

# 2. Audit m5k
m5_pose_count = sum(1 for f in poses_dir.glob("*.pose"))
m5_npy_count = sum(1 for f in processed_dir.glob("*.npy"))
out["manifest_5k_audit"] = {
    "rows": len(m5),
    "unique_ids": len(m5_ids),
    "unique_video_refs": len(m5_vref_set),
    "splits": dict(Counter(r["split"] for r in m5)),
    "pose_files_in_dir": m5_pose_count,
    "npy_files_in_dir": m5_npy_count,
    "cross_split_video_refs_count": len(cross_split_vrefs_5k),
    "cross_split_video_refs_sample": dict(list(cross_split_vrefs_5k.items())[:10]),
}

# 3. Inspect exact 19 overlapping ISL-FS-Dense video_refs and 438 cached clips in m5k
r_loc = requests.get("https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/main/localization_timestamps.csv", timeout=15)
r_lt = requests.get("https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/main/letter_timestamps.csv", timeout=15)
r_ss = requests.get("https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/main/signer_split.csv", timeout=15)

loc_rows = list(csv.DictReader(io.StringIO(r_loc.text)))
lt_rows = list(csv.DictReader(io.StringIO(r_lt.text)))
ss_rows = list(csv.DictReader(io.StringIO(r_ss.text)))

ss_by_uid = {r["uid"]: r for r in ss_rows}
fs_vids = set(r["video_id"] for r in loc_rows)
overlap_vids = sorted(m5_vref_set & fs_vids)

# For each of the 19 overlapping videos, compare local m5k clip metadata vs ISL-FS-Dense segments
overlap_details = []
lt_by_vid = defaultdict(list)
for r in lt_rows:
    lt_by_vid[r["video_id"]].append(r)
loc_by_vid = defaultdict(list)
for r in loc_rows:
    loc_by_vid[r["video_id"]].append(r)

m5_by_vid = defaultdict(list)
for r in m5:
    if r["video_ref"] in fs_vids:
        m5_by_vid[r["video_ref"]].append(r)

# Check oEmbed availability for the 19 overlapping videos
for vid in overlap_vids:
    clips = m5_by_vid[vid]
    segs = loc_by_vid[vid]
    letters = lt_by_vid[vid]
    signers = sorted(set(r["signer"] for r in letters))
    fs_signer_splits = sorted(set(r["signer_split"] for r in letters))
    fs_std_splits = sorted(set(r["standard_split"] for r in letters))
    isign_splits = sorted(set(r["split"] for r in clips))
    pose_ok = sum(1 for r in clips if (poses_dir / f"{r['id']}.pose").exists())
    npy_ok = sum(1 for r in clips if (processed_dir / f"{r['id']}.npy").exists())
    try:
        resp = requests.get(
            "https://www.youtube.com/oembed",
            params={"url": f"https://www.youtube.com/watch?v={vid}", "format": "json"},
            timeout=6,
        )
        yt_ok = resp.status_code == 200
        yt_code = resp.status_code
    except Exception:
        yt_ok = False
        yt_code = None

    overlap_details.append({
        "video_ref": vid,
        "local_m5k_clips": len(clips),
        "local_pose_present": pose_ok,
        "local_npy_present": npy_ok,
        "isign_splits": isign_splits,
        "isl_fs_segments_count": len(segs),
        "isl_fs_dense_letter_rows": len(letters),
        "isl_fs_signers": signers,
        "isl_fs_signer_splits": fs_signer_splits,
        "isl_fs_standard_splits": fs_std_splits,
        "isl_fs_transcripts": [s["transcript"] for s in segs],
        "isl_fs_seg_windows_sec": [[float(s["start_sec"]), float(s["end_sec"])] for s in segs],
        "youtube_oembed_status": yt_code,
        "youtube_accessible": yt_ok,
        "isign_in_477_pilot": any(r["id"] in m477_ids for r in clips),
    })

out["isl_fs_dense_overlap_19"] = {
    "overlapping_video_count": len(overlap_vids),
    "total_local_cached_clips": sum(d["local_m5k_clips"] for d in overlap_details),
    "total_isl_fs_segments": sum(d["isl_fs_segments_count"] for d in overlap_details),
    "total_isl_fs_letter_rows": sum(d["isl_fs_dense_letter_rows"] for d in overlap_details),
    "signer_split_conflicts_with_isign": [
        {
            "video_ref": d["video_ref"],
            "isign_splits": d["isign_splits"],
            "isl_fs_signers": d["isl_fs_signers"],
            "isl_fs_signer_splits": d["isl_fs_signer_splits"],
            "isl_fs_standard_splits": d["isl_fs_standard_splits"],
        }
        for d in overlap_details
        if set(d["isign_splits"]) != set(d["isl_fs_signer_splits"])
    ],
    "videos": overlap_details,
}

# 4. Summarize Stage A 274 canonical train glosses by frequency for prompt coverage planning
cm = list(csv.DictReader(open(R / "datasets/metadata/conversational_manifest_p12_8.csv", encoding="utf-8")))
gloss_freq = Counter(t for r in cm if r["split"] == "train" for t in r["isl_gloss_canonical"].split())
out["stage_a_train_gloss_stats"] = {
    "unique_glosses": len(gloss_freq),
    "top_60_glosses": gloss_freq.most_common(60),
}

out_path = R / "logs/p12_12_local_pilot_audit.json"
out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
print("Wrote", out_path)
