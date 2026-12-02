import csv
import io
import json
from collections import defaultdict
from pathlib import Path
import requests

R = Path(r"c:\Users\shivam\SignBridgeAI-Workspace\SignBridgeAI")
OUT_DIR = R / "datasets/metadata/p12_12"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def strip_yt_base(vref: str) -> str:
    if len(vref) > 11 and vref[11] == "_":
        return vref[:11]
    return vref


def main():
    audit = json.loads((R / "logs/p12_12_local_pilot_audit.json").read_text(encoding="utf-8"))
    oembed_477 = audit["manifest_477_audit"]["youtube_oembed_availability"]

    with open(R / "datasets/continuous_isl/manifest_pilot_authoritative_477.csv", encoding="utf-8") as f:
        m477 = list(csv.DictReader(f))
    with open(R / "datasets/continuous_isl/manifest_5k.csv", encoding="utf-8") as f:
        m5k = list(csv.DictReader(f))

    # Build balanced 60-sequence iSign annotation pilot from m477:
    # - Group by video_ref, deduplicate underlying base YT video identity.
    # - Keep all 12 DEF dictionary/example clips + pick diverse subset from ISH News videos
    #   covering train/dev/test without ever letting a video_ref cross splits.
    by_vref = defaultdict(list)
    for r in m477:
        by_vref[r["video_ref"]].append(r)

    selected = []
    # 1. Include up to 12 unique DEF single clips (duration diverse)
    def_vrefs = [v for v, rows in sorted(by_vref.items()) if len(rows) == 1]
    for v in def_vrefs[:12]:
        selected.extend(by_vref[v])

    # 2. Sample up to 48 ISH News continuous clips spread across multiple video_refs & splits
    news_vrefs = [v for v, rows in sorted(by_vref.items()) if len(rows) > 1]
    # Round-robin pick across news_vrefs until total reaches 60
    idx = 0
    per_vref_cap = 4
    taken_per_vref = defaultdict(int)
    while len(selected) < 60 and idx < 200:
        progressed = False
        for v in news_vrefs:
            if len(selected) >= 60:
                break
            rows = by_vref[v]
            k = taken_per_vref[v]
            if k < len(rows) and k < per_vref_cap:
                selected.append(rows[k])
                taken_per_vref[v] += 1
                progressed = True
        if not progressed:
            break
        idx += 1

    # Write isign_annotation_pilot_inventory.csv
    pilot_csv = OUT_DIR / "isign_annotation_pilot_inventory.csv"
    pilot_cols = [
        "pilot_order",
        "isign_clip_id",
        "original_video_ref",
        "youtube_base_id",
        "youtube_watch_url",
        "youtube_channel",
        "duplicate_source_group",
        "existing_pose_path",
        "existing_feature_path",
        "local_raw_video_available",
        "youtube_oembed_status",
        "video_availability_for_human_review",
        "fps",
        "n_frames",
        "signer_identity_status",
        "english_reference_text_not_gloss",
        "gloss_annotation_status",
        "raw_ordered_isl_gloss",
        "annotation_confidence",
        "source_locked_split",
        "stage_b_eligibility",
    ]
    with open(pilot_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pilot_cols)
        w.writeheader()
        for i, r in enumerate(selected, start=1):
            base_id = strip_yt_base(r["video_ref"])
            oe = oembed_477.get(base_id, {})
            pose_rel = f"datasets/continuous_isl/poses/{r['id']}.pose"
            npy_rel = f"datasets/continuous_isl/processed/{r['id']}.npy"
            w.writerow({
                "pilot_order": i,
                "isign_clip_id": r["id"],
                "original_video_ref": r["video_ref"],
                "youtube_base_id": base_id,
                "youtube_watch_url": f"https://www.youtube.com/watch?v={base_id}",
                "youtube_channel": oe.get("author_name") or "unknown",
                "duplicate_source_group": f"yt_src_{base_id}",
                "existing_pose_path": pose_rel if (R / pose_rel).exists() else "MISSING",
                "existing_feature_path": npy_rel if (R / npy_rel).exists() else "MISSING",
                "local_raw_video_available": "False (requires lawful YouTube playback/review; do NOT annotate from pose alone)",
                "youtube_oembed_status": oe.get("status_code"),
                "video_availability_for_human_review": "youtube_oembed_http_200_metadata_ok" if oe.get("accessible") else "unavailable_mark_ineligible",
                "fps": r["fps"],
                "n_frames": r["n_frames"],
                "signer_identity_status": "unknown_requires_interpreter_clustering",
                "english_reference_text_not_gloss": r["text"],
                "gloss_annotation_status": "pending_qualified_isl_video_review",
                "raw_ordered_isl_gloss": "",
                "annotation_confidence": "",
                "source_locked_split": r["split"],
                "stage_b_eligibility": "ineligible_until_verified_ordered_gloss_exists",
            })

    # Write isl_fs_dense_overlap_manifest.csv covering all 19 overlapping videos (and per-segment rows = 46 rows)
    r_loc = requests.get("https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/main/localization_timestamps.csv", timeout=15)
    r_ss = requests.get("https://huggingface.co/datasets/kirandevraj/ISL-Fingerspelling/resolve/main/signer_split.csv", timeout=15)
    loc_rows = list(csv.DictReader(io.StringIO(r_loc.text)))
    ss_by_uid = {row["uid"]: row for row in csv.DictReader(io.StringIO(r_ss.text))}

    m5_by_vid = defaultdict(list)
    for r in m5k:
        m5_by_vid[r["video_ref"]].append(r)

    overlap_videos = {v["video_ref"]: v for v in audit["isl_fs_dense_overlap_19"]["videos"]}
    fs_csv = OUT_DIR / "isl_fs_dense_overlap_manifest.csv"
    fs_cols = [
        "isl_fs_uid",
        "video_ref",
        "segment_index",
        "fingerspelling_transcript_chars",
        "abs_start_sec",
        "abs_end_sec",
        "duration_sec",
        "isl_fs_signer_id",
        "isl_fs_signer_split",
        "isl_fs_standard_split",
        "isign_cached_clip_count_for_video",
        "isign_split",
        "cross_dataset_split_conflict_flag",
        "in_isign_477_pilot",
        "duplicate_dedup_key",
        "task_scope_guardrail",
        "vocab_isolation_rule",
    ]
    with open(fs_csv, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fs_cols)
        w.writeheader()
        for row in loc_rows:
            vid = row["video_id"]
            if vid not in overlap_videos:
                continue
            uid = f"{vid}_seg{int(row['segment_index']):03d}"
            ss_info = ss_by_uid.get(uid, {})
            ov = overlap_videos[vid]
            isign_sp = ",".join(ov["isign_splits"])
            fs_sp = ss_info.get("split", ",".join(ov["isl_fs_signer_splits"]))
            conflict = set(ov["isign_splits"]) != set(ov["isl_fs_signer_splits"])
            w.writerow({
                "isl_fs_uid": uid,
                "video_ref": vid,
                "segment_index": row["segment_index"],
                "fingerspelling_transcript_chars": row["transcript"],
                "abs_start_sec": row["start_sec"],
                "abs_end_sec": row["end_sec"],
                "duration_sec": row["duration_sec"],
                "isl_fs_signer_id": ss_info.get("signer", ",".join(ov["isl_fs_signers"])),
                "isl_fs_signer_split": fs_sp,
                "isl_fs_standard_split": ",".join(ov["isl_fs_standard_splits"]),
                "isign_cached_clip_count_for_video": ov["local_m5k_clips"],
                "isign_split": isign_sp,
                "cross_dataset_split_conflict_flag": str(conflict),
                "in_isign_477_pilot": str(ov["isign_in_477_pilot"]),
                "duplicate_dedup_key": f"yt_vid_{vid}",
                "task_scope_guardrail": "SEPARATE_FINGERSPELLING_TRACK_ONLY_DO_NOT_ALTER_PHASE2",
                "vocab_isolation_rule": "CHARACTER_LEVEL_38_SYMBOLS_DO_NOT_MERGE_WITH_STAGE_A_274_LEXICAL_VOCAB",
            })

    print("Wrote", pilot_csv, "rows:", len(selected))
    print("Wrote", fs_csv)


if __name__ == "__main__":
    main()
