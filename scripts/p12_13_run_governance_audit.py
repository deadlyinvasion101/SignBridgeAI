"""Generate the P12.13 Governance Integration & Manifest Eligibility Audit Log."""

import csv
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R.parent))
sys.path.insert(0, str(R))

from SignBridgeAI.src.conversational.governance import (
    GovernanceRegistry,
    build_derived_feature_provenance,
)


def main():
    reg = GovernanceRegistry()

    audit = {
        "phase": "P12.13",
        "authoritative_register_path": str(reg.register_path),
        "authoritative_register_sha256": reg.register_sha256,
        "register_entry_count": len(reg.entries),
        "legacy_p12_12_register_ignored_for_truth": True,
        "audits": {},
    }

    # 1. Audit P12.8 Stage A continuous manifest against stage_a_ctc
    p12_8_csv = R / "datasets/metadata/conversational_manifest_p12_8.csv"
    with open(p12_8_csv, encoding="utf-8", newline="") as f:
        p12_8_rows = list(csv.DictReader(f))
    elig_p12_8, rep_p12_8 = reg.validate_manifest_for_release(
        p12_8_rows,
        target_task="stage_a_ctc",
        checkpoint_id="audit_p12_8_stage_a",
        strict=False,
    )
    audit["audits"]["conversational_manifest_p12_8_stage_a"] = {
        "total_samples": rep_p12_8.total_samples,
        "eligible_count": rep_p12_8.eligible_count,
        "blocked_count": rep_p12_8.blocked_count,
        "failure_reason_counts": rep_p12_8.failure_reason_counts,
        "non_commercial_sample_count": rep_p12_8.non_commercial_sample_count,
        "cross_split_source_video_leaks": rep_p12_8.cross_split_source_video_leaks,
        "checkpoint_provenance": rep_p12_8.checkpoint_provenance,
    }

    # 2. Audit P12.10 isolated manifest under BOTH stage_a_ctc (expected BLOCKED methodologically) & isolated_visual_pretraining (expected ELIGIBLE)
    p12_10_csv = R / "datasets/metadata/p12_10_isolated_manifest.csv"
    with open(p12_10_csv, encoding="utf-8", newline="") as f:
        p12_10_rows = []
        for row in csv.DictReader(f):
            r_copy = dict(row)
            r_copy["dataset_source"] = "INCLUDE"
            p12_10_rows.append(r_copy)
    _, rep_iso_ctc = reg.validate_manifest_for_release(
        p12_10_rows, target_task="stage_a_ctc", checkpoint_id="audit_include_ctc", strict=False
    )
    elig_iso, rep_iso = reg.validate_manifest_for_release(
        p12_10_rows, target_task="isolated_visual_pretraining", checkpoint_id="audit_include_isolated", strict=False
    )
    audit["audits"]["p12_10_include_subset"] = {
        "as_stage_a_ctc": {
            "eligible_count": rep_iso_ctc.eligible_count,
            "blocked_count": rep_iso_ctc.blocked_count,
            "failure_reason_counts": rep_iso_ctc.failure_reason_counts,
        },
        "as_isolated_visual_pretraining": {
            "eligible_count": rep_iso.eligible_count,
            "blocked_count": rep_iso.blocked_count,
            "non_commercial_sample_count": rep_iso.non_commercial_sample_count,
            "checkpoint_provenance": rep_iso.checkpoint_provenance,
        },
    }

    # 3. Audit P12.12 60-clip iSign pilot inventory (must remain 100% BLOCKED)
    isign_pilot_csv = R / "datasets/metadata/p12_12/isign_annotation_pilot_inventory.csv"
    with open(isign_pilot_csv, encoding="utf-8", newline="") as f:
        isign_pilot_rows = []
        for row in csv.DictReader(f):
            r_copy = dict(row)
            r_copy["sample_id"] = row["isign_clip_id"]
            r_copy["dataset_source"] = "iSign_Human_Glossed_Pilot_Planned"
            r_copy["split"] = row["source_locked_split"]
            isign_pilot_rows.append(r_copy)
    _, rep_isign_pilot = reg.validate_manifest_for_release(
        isign_pilot_rows, target_task="stage_a_ctc", checkpoint_id="audit_isign_pilot_60", strict=False
    )
    audit["audits"]["p12_12_isign_60_clip_pilot"] = {
        "total_samples": rep_isign_pilot.total_samples,
        "eligible_count": rep_isign_pilot.eligible_count,
        "blocked_count": rep_isign_pilot.blocked_count,
        "failure_reason_counts": rep_isign_pilot.failure_reason_counts,
    }

    # 4. Audit ISL-FS-Dense 19-video overlap manifest under BOTH fingerspelling_ctc & stage_a_ctc
    fs_csv = R / "datasets/metadata/p12_12/isl_fs_dense_overlap_manifest.csv"
    with open(fs_csv, encoding="utf-8", newline="") as f:
        fs_rows = []
        for row in csv.DictReader(f):
            r_copy = dict(row)
            r_copy["sample_id"] = row["isl_fs_uid"]
            r_copy["dataset_source"] = "ISL-FS-Dense"
            r_copy["feature_source"] = "GloSL_ISL_Mirror"
            r_copy["feature_alignment_verified"] = False
            r_copy["split"] = row["isl_fs_signer_split"]
            fs_rows.append(r_copy)
    elig_fs, rep_fs = reg.validate_manifest_for_release(
        fs_rows, target_task="fingerspelling_ctc", checkpoint_id="audit_isl_fs_overlap", strict=False
    )
    _, rep_fs_ctc = reg.validate_manifest_for_release(
        fs_rows, target_task="stage_a_ctc", checkpoint_id="audit_isl_fs_as_stage_a", strict=False
    )
    audit["audits"]["p12_12_isl_fs_dense_19_video_overlap"] = {
        "as_fingerspelling_ctc": {
            "total_samples": rep_fs.total_samples,
            "eligible_count": rep_fs.eligible_count,
            "quarantined_count": rep_fs.quarantined_count,
            "quarantined_sample_ids": rep_fs.quarantined_sample_ids,
            "non_commercial_sample_count": rep_fs.non_commercial_sample_count,
            "blocked_count": rep_fs.blocked_count,
            "failure_reason_counts": rep_fs.failure_reason_counts,
            "checkpoint_provenance": rep_fs.checkpoint_provenance,
        },
        "as_stage_a_ctc": {
            "eligible_count": rep_fs_ctc.eligible_count,
            "quarantined_count": rep_fs_ctc.quarantined_count,
            "blocked_count": rep_fs_ctc.blocked_count,
            "failure_reason_counts": rep_fs_ctc.failure_reason_counts,
        },
    }

    # 5. Audit external/planned sources explicitly (FDMSE-ISL, ISH-NEWS, Native-Signer Pilot)
    sample_probes = [
        {"sample_id": "probe_fdmse", "dataset_source": "FDMSE-ISL", "source_video_id": "sign01.mp4"},
        {"sample_id": "probe_ish_ann", "dataset_source": "ISH_NEWS_Derived_Annotations", "video_ref": "ish_01"},
        {"sample_id": "probe_ish_vid", "dataset_source": "ISH_NEWS_Original_Broadcast_Videos", "video_ref": "ish_01"},
        {"sample_id": "probe_native", "dataset_source": "Native_Signer_Pilot_Planned", "source_video_id": "ns_01", "isl_gloss": "HELLO"},
        {"sample_id": "probe_glosl_pose", "dataset_source": "GloSL_ISL_Mirror", "video_ref": "5J3Z5yoQhbM--0"},
    ]
    probe_decisions = {}
    for row in sample_probes:
        task = "visual_pretraining_sign_clip" if "glosl" in row["sample_id"] else (
            "isolated_visual_pretraining" if "fdmse" in row["sample_id"] else "stage_a_ctc"
        )
        dec = reg.evaluate_sample(row, target_task=task)
        entry = reg.get_entry(dec.resolved_entry_id)
        probe_decisions[row["sample_id"]] = {
            "decision": dec.to_dict(),
            "derived_feature_provenance_preview": build_derived_feature_provenance(
                sample_id=row["sample_id"],
                decision=dec,
                register_entry=entry,
                feature_path=f"datasets/processed/preview/{row['sample_id']}.npy",
            ),
        }
    audit["audits"]["representative_source_probes"] = probe_decisions

    out_path = R / "logs/p12_13_governance_integration_audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("Wrote", out_path)


if __name__ == "__main__":
    main()
