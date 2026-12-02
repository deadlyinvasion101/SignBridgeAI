"""Comprehensive unit tests for P12.14 Native ISL Pilot Data-Intake Validator.

All tests operate strictly on synthetic temporary files created inside pytest's
``tmp_path``. No real participant recordings are created or referenced.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np
import pytest

from SignBridgeAI.src.conversational import (
    AUTHORITATIVE_REGISTER_REL,
    GovernanceViolationError,
    NativePilotIntakeValidator,
    REQUIRED_PILOT_MANIFEST_COLUMNS,
    SupersededRegisterError,
    compute_file_sha256,
    is_valid_pseudonymous_signer_id,
    render_human_readable_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent


def _write_synthetic_video(
    path: Path,
    *,
    width: int = 640,
    height: int = 480,
    fps: float = 25.0,
    num_frames: int = 20,
    color_seed: int = 17,
) -> Tuple[Path, str]:
    """Create a synthetic non-empty MP4 (or AVI fallback) clip inside tmp_path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    if not writer.isOpened() and path.suffix.lower() != ".avi":
        path = path.with_suffix(".avi")
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
    assert writer.isOpened(), f"Failed to initialize synthetic OpenCV VideoWriter for {path}"

    rng = np.random.default_rng(color_seed)
    base_color = rng.integers(30, 220, size=3, dtype=np.uint8)
    for idx in range(num_frames):
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = base_color
        cv2.putText(
            frame,
            f"SYNTH-{color_seed}-F{idx}",
            (20, max(40, height // 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        writer.write(frame)
    writer.release()
    assert path.exists() and path.stat().st_size > 0
    return path, compute_file_sha256(path)


def _make_valid_row(
    tmp_path: Path,
    *,
    sample_id: str = "PILOT_S01_001",
    signer_id: str = "ns_pilot_s01",
    prompt_id: str = "P_001",
    sentence_id: str = "SENT_001",
    utterance_group_id: str = "UG_S01_001",
    camera_view: str = "front",
    take_id: str = "T1",
    split: str = "train",
    color_seed: int = 101,
    width: int = 640,
    height: int = 480,
    fps: float = 25.0,
    num_frames: int = 20,
    **overrides: Any,
) -> Dict[str, Any]:
    vid_rel = f"videos/{sample_id}.mp4"
    vpath, sha = _write_synthetic_video(
        tmp_path / vid_rel,
        width=width,
        height=height,
        fps=fps,
        num_frames=num_frames,
        color_seed=color_seed,
    )
    row: Dict[str, Any] = {
        "sample_id": sample_id,
        "dataset_source": "Native_Signer_Pilot_Planned",
        "provenance_ref": f"pilot_intake/{sample_id}",
        "signer_id": signer_id,
        "native_signer_status": "native_deaf",
        "prompt_id": prompt_id,
        "sentence_id": sentence_id,
        "utterance_group_id": utterance_group_id,
        "camera_view": camera_view,
        "take_id": take_id,
        "video_path": str(vpath.relative_to(tmp_path)),
        "sha256": sha,
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": num_frames,
        "duration_sec": round(num_frames / fps, 3),
        "raw_ordered_isl_gloss": "TOMORROW MORNING I SCHOOL GO",
        "canonical_ordered_isl_gloss": "TOMORROW MORNING I SCHOOL GO",
        "english_translation": "I am going to school tomorrow morning.",
        "annotator_id": "ann_native_01",
        "reviewer_id": "rev_interp_01",
        "annotation_confidence": "high",
        "annotation_status": "verified_dual_review",
        "gloss_timestamps_json": "",
        "recording_consent_status": "granted",
        "research_use_permission": "granted",
        "model_training_permission": "granted",
        "public_distribution_permission": "restricted_internal_only",
        "institutional_ethics_approved": "approved",
        "face_free_verified": "verified",
        "split": split,
    }
    row.update(overrides)
    return row


def test_template_headers_and_authoritative_register_integrity() -> None:
    """Ensure P12.14 manifest template matches REQUIRED_PILOT_MANIFEST_COLUMNS with 0 fake rows."""
    tmpl = PROJECT_ROOT / "datasets/metadata/p12_14/native_pilot_intake_manifest_template.csv"
    assert tmpl.exists()
    with tmpl.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))
    assert len(reader) == 1, "Manifest template must contain header only and zero fabricated rows"
    assert reader[0] == REQUIRED_PILOT_MANIFEST_COLUMNS

    superseded = PROJECT_ROOT / "datasets/metadata/dataset_source_license_and_policy_register.csv"
    with pytest.raises(SupersededRegisterError):
        NativePilotIntakeValidator(governance_register_path=superseded)

    assert (PROJECT_ROOT / AUTHORITATIVE_REGISTER_REL).exists()


def test_valid_samples_permissions_and_cohort_adequacy(tmp_path: Path) -> None:
    """Validate internal-only vs public permission split and Protocol A adequacy tracking."""
    rows = [
        _make_valid_row(
            tmp_path,
            sample_id="PILOT_S01_001",
            signer_id="ns_pilot_s01",
            sentence_id="SENT_001",
            split="train",
            color_seed=1,
            public_distribution_permission="restricted_internal_only",
        ),
        _make_valid_row(
            tmp_path,
            sample_id="PILOT_S02_001",
            signer_id="ns_pilot_s02",
            sentence_id="SENT_002",
            utterance_group_id="UG_S02_001",
            split="val",
            color_seed=2,
            public_distribution_permission="public_pose_only",
            gloss_timestamps_json=json.dumps(
                [
                    {"gloss": "TOMORROW", "start_frame": 1, "end_frame": 5},
                    {"gloss": "SCHOOL", "start_frame": 6, "end_frame": 12},
                ]
            ),
        ),
        _make_valid_row(
            tmp_path,
            sample_id="PILOT_S03_001",
            signer_id="ns_pilot_s03",
            sentence_id="SENT_003",
            utterance_group_id="UG_S03_001",
            split="test",
            color_seed=3,
            public_distribution_permission="granted",
        ),
    ]
    validator = NativePilotIntakeValidator(video_root=tmp_path)
    eligible, quarantined, report = validator.validate_records(
        rows, protocol_mode="protocol_a_unseen_signer", strict=True
    )

    assert len(eligible) == 3
    assert len(quarantined) == 0
    assert report.eligible_training_count == 3
    assert report.eligible_internal_only_count == 1
    assert report.eligible_public_count == 2
    assert report.sample_results[0]["final_intake_status"] == "ELIGIBLE_INTERNAL"
    assert report.sample_results[0]["public_distribution_status"] == "INTERNAL_ONLY"
    assert report.sample_results[1]["final_intake_status"] == "ELIGIBLE_PUBLIC"
    assert report.sample_results[2]["final_intake_status"] == "ELIGIBLE_PUBLIC"
    for sr in report.sample_results:
        assert sr["recording_consent_status"] == "GRANTED"
        assert sr["research_use_permission_status"] == "GRANTED"
        assert sr["model_training_permission_status"] == "GRANTED"
        assert sr["derived_feature_provenance"]["face_free_verified"] is True

    proto_a = report.split_assessments["protocol_a_unseen_signer"]
    assert proto_a["leakage_free"] is True
    assert proto_a["cohort_or_corpus_adequate"] is True

    # Small single-signer workflow-validation cohort is flagged inadequate for accuracy claims
    _, _, small_report = validator.validate_records(
        rows[:1], protocol_mode="both", strict=False
    )
    assert small_report.split_assessments["protocol_a_unseen_signer"]["cohort_or_corpus_adequate"] is False
    assert small_report.split_assessments["protocol_b_unseen_sentence"]["cohort_or_corpus_adequate"] is False


def test_missing_consent_and_ethics_quarantined(tmp_path: Path) -> None:
    """Verify missing consent or missing institutional ethics quarantines the sample."""
    row = _make_valid_row(
        tmp_path,
        sample_id="PILOT_NO_CONSENT",
        recording_consent_status="denied",
        institutional_ethics_approved="pending",
    )
    validator = NativePilotIntakeValidator(video_root=tmp_path)
    eligible, quarantined, report = validator.validate_records([row])
    assert len(eligible) == 0
    assert len(quarantined) == 1
    sr = report.sample_results[0]
    assert sr["recording_consent_status"] == "BLOCKED"
    assert sr["final_intake_status"] == "QUARANTINED"
    assert "MISSING_RECORDING_CONSENT" in sr["quarantine_reasons"]
    assert "INSTITUTIONAL_ETHICS_NOT_APPROVED" in sr["quarantine_reasons"]
    assert any(r.startswith("GOVERNANCE:") for r in sr["quarantine_reasons"])


def test_independent_training_permission_refusal(tmp_path: Path) -> None:
    """Participant consents to recording + research review but denies ML model training."""
    row = _make_valid_row(
        tmp_path,
        sample_id="PILOT_NO_TRAIN",
        recording_consent_status="granted",
        research_use_permission="granted",
        model_training_permission="denied",
        public_distribution_permission="restricted_internal_only",
    )
    validator = NativePilotIntakeValidator(video_root=tmp_path)
    eligible, quarantined, report = validator.validate_records([row])
    assert len(eligible) == 0
    assert len(quarantined) == 1
    sr = report.sample_results[0]
    assert sr["recording_consent_status"] == "GRANTED"
    assert sr["research_use_permission_status"] == "GRANTED"
    assert sr["model_training_permission_status"] == "BLOCKED"
    assert sr["public_distribution_status"] == "INTERNAL_ONLY"
    assert "MISSING_MODEL_TRAINING_PERMISSION" in sr["quarantine_reasons"]
    assert sr["final_intake_status"] == "QUARANTINED"


def test_missing_unreadable_and_low_spec_video_files(tmp_path: Path) -> None:
    """Missing video files, corrupt zero-byte files, and low-res/low-fps videos fail validation."""
    missing_row = _make_valid_row(tmp_path, sample_id="PILOT_MISSING_VID", color_seed=11)
    (tmp_path / missing_row["video_path"]).unlink()

    corrupt_path = tmp_path / "videos/PILOT_CORRUPT.mp4"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_bytes(b"")
    corrupt_row = _make_valid_row(tmp_path, sample_id="PILOT_CORRUPT_HELPER", color_seed=12)
    corrupt_row["sample_id"] = "PILOT_CORRUPT"
    corrupt_row["video_path"] = "videos/PILOT_CORRUPT.mp4"
    corrupt_row["sha256"] = ""

    low_res_row = _make_valid_row(
        tmp_path,
        sample_id="PILOT_LOW_RES",
        signer_id="ns_pilot_s02",
        utterance_group_id="UG_LOW",
        sentence_id="SENT_LOW",
        width=320,
        height=240,
        fps=10.0,
        num_frames=3,
        color_seed=13,
    )

    validator = NativePilotIntakeValidator(video_root=tmp_path)
    eligible, quarantined, _ = validator.validate_records([missing_row, corrupt_row, low_res_row])
    assert len(eligible) == 0
    assert len(quarantined) == 3
    by_id = {q["sample_id"]: q["quarantine_reasons"] for q in quarantined}
    assert "MISSING_VIDEO_FILE" in by_id["PILOT_MISSING_VID"]
    assert "UNREADABLE_OR_EMPTY_VIDEO_FILE" in by_id["PILOT_CORRUPT"]
    assert any(r.startswith("INSUFFICIENT_VIDEO_RESOLUTION") for r in by_id["PILOT_LOW_RES"])
    assert any(r.startswith("INSUFFICIENT_FPS") for r in by_id["PILOT_LOW_RES"])
    assert any(r.startswith("DURATION_OUT_OF_RANGE") for r in by_id["PILOT_LOW_RES"])


def test_duplicate_sha256_sha_mismatch_and_pii_signer_id(tmp_path: Path) -> None:
    """Detect duplicate video hashes, checksum mismatches, and PII-containing signer IDs."""
    r1 = _make_valid_row(tmp_path, sample_id="PILOT_DUP_1", color_seed=21)
    r2 = _make_valid_row(
        tmp_path,
        sample_id="PILOT_DUP_2",
        utterance_group_id="UG_S01_002",
        sentence_id="SENT_002",
        video_path=r1["video_path"],
        sha256=r1["sha256"],
    )
    r3 = _make_valid_row(
        tmp_path,
        sample_id="PILOT_BAD_SHA",
        signer_id="john.doe@gmail.com",
        utterance_group_id="UG_PII",
        sentence_id="SENT_003",
        color_seed=22,
        sha256="0" * 64,
    )
    assert is_valid_pseudonymous_signer_id("ns_pilot_s01") is True
    assert is_valid_pseudonymous_signer_id("john.doe@gmail.com") is False

    validator = NativePilotIntakeValidator(video_root=tmp_path)
    eligible, quarantined, report = validator.validate_records([r1, r2, r3])
    assert len(eligible) == 0
    assert len(quarantined) == 3
    assert len(report.duplicate_sha256_groups) == 1
    by_id = {q["sample_id"]: q["quarantine_reasons"] for q in quarantined}
    assert any(r.startswith("DUPLICATE_VIDEO_SHA256:") for r in by_id["PILOT_DUP_1"])
    assert any(r.startswith("DUPLICATE_VIDEO_SHA256:") for r in by_id["PILOT_DUP_2"])
    assert "SHA256_MISMATCH" in by_id["PILOT_BAD_SHA"]
    assert "NON_PSEUDONYMOUS_OR_INVALID_SIGNER_ID" in by_id["PILOT_BAD_SHA"]


def test_annotation_qa_missing_uncertain_and_intentionally_empty(tmp_path: Path) -> None:
    """Distinguish missing annotation, [UNCERTAIN] quarantine, and verified intentionally empty clips."""
    r_missing = _make_valid_row(
        tmp_path,
        sample_id="PILOT_MISS_ANN",
        raw_ordered_isl_gloss="",
        canonical_ordered_isl_gloss="",
        reviewer_id="",
        annotation_status="draft",
        color_seed=31,
    )
    r_uncertain = _make_valid_row(
        tmp_path,
        sample_id="PILOT_UNCERTAIN",
        utterance_group_id="UG_UNC",
        sentence_id="SENT_UNC",
        raw_ordered_isl_gloss="I [UNCERTAIN:SCHOOL] GO",
        canonical_ordered_isl_gloss="I [UNCERTAIN:SCHOOL] GO",
        annotation_confidence="low",
        annotation_status="uncertain",
        color_seed=32,
    )
    r_empty = _make_valid_row(
        tmp_path,
        sample_id="PILOT_EMPTY",
        utterance_group_id="UG_EMP",
        sentence_id="SENT_EMP",
        raw_ordered_isl_gloss="[EMPTY]",
        canonical_ordered_isl_gloss="[EMPTY]",
        annotation_status="verified_empty",
        color_seed=33,
    )
    r_bad_ts = _make_valid_row(
        tmp_path,
        sample_id="PILOT_BAD_TS",
        utterance_group_id="UG_TS",
        sentence_id="SENT_TS",
        gloss_timestamps_json=json.dumps(
            [
                {"gloss": "A", "start_frame": 10, "end_frame": 12},
                {"gloss": "B", "start_frame": 8, "end_frame": 15},
            ]
        ),
        color_seed=34,
    )

    validator = NativePilotIntakeValidator(video_root=tmp_path)
    eligible, quarantined, _ = validator.validate_records([r_missing, r_uncertain, r_empty, r_bad_ts])
    assert len(eligible) == 0
    assert len(quarantined) == 4
    by_id = {q["sample_id"]: q for q in quarantined}
    assert "MISSING_GLOSS_ANNOTATION" in by_id["PILOT_MISS_ANN"]["quarantine_reasons"]
    assert "MISSING_REVIEWER_ID" in by_id["PILOT_MISS_ANN"]["quarantine_reasons"]
    assert by_id["PILOT_UNCERTAIN"]["annotation_qa_status"] == "QUARANTINED_UNCERTAIN"
    assert "UNCERTAIN_ANNOTATION_REQUIRES_REVIEW" in by_id["PILOT_UNCERTAIN"]["quarantine_reasons"]
    assert by_id["PILOT_EMPTY"]["annotation_qa_status"] == "INTENTIONALLY_EMPTY"
    assert "INTENTIONALLY_EMPTY_CLIP_EXCLUDED_FROM_NONBLANK_CTC" in by_id["PILOT_EMPTY"]["quarantine_reasons"]
    assert "INVALID_GLOSS_TIMESTAMP_INTERVAL" in by_id["PILOT_BAD_TS"]["quarantine_reasons"]


def test_cross_split_signer_sentence_view_and_take_leakage(tmp_path: Path) -> None:
    """Verify Protocol A signer leak, Protocol B sentence leak, and multi-view/take leakage."""
    # Case 1: Protocol A signer leakage (same signer in train and val)
    r_a1 = _make_valid_row(
        tmp_path, sample_id="A1", signer_id="ns_pilot_s01", sentence_id="S1", utterance_group_id="UG1", split="train", color_seed=41
    )
    r_a2 = _make_valid_row(
        tmp_path, sample_id="A2", signer_id="ns_pilot_s01", sentence_id="S2", utterance_group_id="UG2", split="val", color_seed=42
    )
    validator = NativePilotIntakeValidator(video_root=tmp_path)
    _, q_a, rep_a = validator.validate_records([r_a1, r_a2], protocol_mode="protocol_a_unseen_signer")
    assert len(q_a) == 2
    assert rep_a.split_assessments["protocol_a_unseen_signer"]["leakage_free"] is False
    assert all("CROSS_SPLIT_SIGNER_LEAKAGE:train,val" in q["quarantine_reasons"] for q in q_a)

    # Case 2: Protocol B sentence leakage (different signers, same sentence in train and test)
    r_b1 = _make_valid_row(
        tmp_path, sample_id="B1", signer_id="ns_pilot_s01", sentence_id="S_SHARED", utterance_group_id="UG_B1", split="train", color_seed=43
    )
    r_b2 = _make_valid_row(
        tmp_path, sample_id="B2", signer_id="ns_pilot_s02", sentence_id="S_SHARED", utterance_group_id="UG_B2", split="test", color_seed=44
    )
    _, q_b, rep_b = validator.validate_records([r_b1, r_b2], protocol_mode="protocol_b_unseen_sentence")
    assert len(q_b) == 2
    assert rep_b.split_assessments["protocol_b_unseen_sentence"]["leakage_free"] is False
    assert all("CROSS_SPLIT_SENTENCE_LEAKAGE:test,train" in q["quarantine_reasons"] for q in q_b)

    # Case 3: Multi-view / repeated take split across train & val (caught even under Protocol B)
    r_v1 = _make_valid_row(
        tmp_path,
        sample_id="V1_FRONT",
        signer_id="ns_pilot_s05",
        sentence_id="S_MULTI",
        utterance_group_id="UG_MULTI",
        camera_view="front",
        take_id="T1",
        split="train",
        color_seed=45,
    )
    r_v2 = _make_valid_row(
        tmp_path,
        sample_id="V1_SIDE",
        signer_id="ns_pilot_s05",
        sentence_id="S_MULTI",
        utterance_group_id="UG_MULTI",
        camera_view="side_45deg",
        take_id="T1",
        split="val",
        color_seed=46,
    )
    _, q_v, _ = validator.validate_records([r_v1, r_v2], protocol_mode="protocol_a_unseen_signer")
    assert all("CROSS_VIEW_SPLIT_LEAKAGE" in q["quarantine_reasons"] for q in q_v)
    assert all("CROSS_TAKE_SPLIT_LEAKAGE" in q["quarantine_reasons"] for q in q_v)

    # Putting both views in the SAME split passes cleanly
    r_v2_same = dict(r_v2, split="train")
    el_same, q_same, _ = validator.validate_records([r_v1, r_v2_same], protocol_mode="both")
    assert len(el_same) == 2 and len(q_same) == 0


def test_missing_provenance_and_blocked_external_sources(tmp_path: Path) -> None:
    """Missing provenance and unapproved external sources are blocked by GovernanceRegistry."""
    r_no_prov = _make_valid_row(
        tmp_path, sample_id="NO_PROV", provenance_ref="", utterance_group_id="UG_NP", color_seed=51
    )
    r_fdmse = _make_valid_row(
        tmp_path,
        sample_id="EXT_FDMSE",
        dataset_source="FDMSE-ISL",
        provenance_ref="fdmse/clip_001.mp4",
        utterance_group_id="UG_FD",
        sentence_id="SENT_FD",
        color_seed=52,
    )
    r_ish = _make_valid_row(
        tmp_path,
        sample_id="EXT_ISH",
        dataset_source="ISH_NEWS_Derived_Annotations",
        provenance_ref="ish/seg_001",
        utterance_group_id="UG_ISH",
        sentence_id="SENT_ISH",
        color_seed=53,
    )
    r_isign_pilot = _make_valid_row(
        tmp_path,
        sample_id="EXT_ISIGN_PILOT",
        dataset_source="iSign_Human_Glossed_Pilot_Planned",
        provenance_ref="yt_abc123",
        utterance_group_id="UG_IS",
        sentence_id="SENT_IS",
        color_seed=54,
    )

    validator = NativePilotIntakeValidator(video_root=tmp_path)
    eligible, quarantined, report = validator.validate_records([r_no_prov, r_fdmse, r_ish, r_isign_pilot])
    assert len(eligible) == 0
    assert len(quarantined) == 4
    by_id = {q["sample_id"]: q["quarantine_reasons"] for q in quarantined}
    assert "MISSING_REQUIRED_FIELD:provenance_ref" in by_id["NO_PROV"]
    assert "GOVERNANCE:MISSING_PROVENANCE_REF" in by_id["NO_PROV"]
    assert "GOVERNANCE:WRITTEN_APPROVAL_REQUIRED" in by_id["EXT_FDMSE"]
    assert "GOVERNANCE:UNRESOLVED_THIRD_PARTY_RIGHTS" in by_id["EXT_ISH"]
    assert "GOVERNANCE:UNRESOLVED_THIRD_PARTY_RIGHTS" in by_id["EXT_ISIGN_PILOT"]

    with pytest.raises(GovernanceViolationError):
        validator.validate_records([r_no_prov], strict=True)

    md_text = render_human_readable_summary(report)
    assert "SignBridge AI — Native Pilot Data-Intake Validation Summary" in md_text


def test_cli_end_to_end_manifest_validation(tmp_path: Path) -> None:
    """Verify CLI script runs offline on synthetic CSV and outputs JSON and Markdown reports."""
    r1 = _make_valid_row(tmp_path, sample_id="CLI_OK_1", color_seed=61)
    r2 = _make_valid_row(
        tmp_path,
        sample_id="CLI_BAD_2",
        signer_id="ns_pilot_s02",
        utterance_group_id="UG_CLI_2",
        sentence_id="SENT_CLI_2",
        model_training_permission="denied",
        color_seed=62,
    )
    manifest_csv = tmp_path / "pilot_manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_PILOT_MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerow(r1)
        writer.writerow(r2)

    out_json = tmp_path / "report.json"
    out_md = tmp_path / "summary.md"
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts/p12_14_validate_pilot_intake.py"),
            "--manifest",
            str(manifest_csv),
            "--video-root",
            str(tmp_path),
            "--protocol",
            "both",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "training_eligible=1 | quarantined=1" in proc.stdout
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["total_samples"] == 2
    assert parsed["eligible_training_count"] == 1
    assert parsed["quarantined_count"] == 1
    assert out_md.exists() and "MISSING_MODEL_TRAINING_PERMISSION" in out_md.read_text(encoding="utf-8")
