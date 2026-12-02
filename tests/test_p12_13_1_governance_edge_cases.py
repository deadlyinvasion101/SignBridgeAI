"""Phase 12.13.1 Adversarial Governance & Cross-Dataset Provenance Edge-Case Tests."""

import csv
from pathlib import Path
import sys
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational import (
    GovernanceRegistry,
    GovernanceViolationError,
    build_checkpoint_provenance_record,
)


@pytest.fixture
def registry() -> GovernanceRegistry:
    return GovernanceRegistry()


def test_adv_1_licensed_annotations_but_uncleared_source_video(registry):
    dec = registry.evaluate_sample(
        {
            "sample_id": "adv_vid_1",
            "dataset_source": "ISL-FS-Dense",
            "video_ref": "0xG_XhIVARk_seg000",
            "requires_raw_video": True,
            "youtube_oembed_status": 200,
        },
        target_task="fingerspelling_ctc",
    )
    assert dec.annotation_use_eligibility == "ELIGIBLE_WITH_RESTRICTIONS"
    assert dec.underlying_video_permission_status == "BLOCKED_UNCLEARED_SOURCE_VIDEO"
    assert dec.training_eligibility_decision == "BLOCKED"
    assert "UNRESOLVED_THIRD_PARTY_VIDEO_RIGHTS" in dec.failure_reasons
    assert "YOUTUBE_OEMBED_HTTP200_NOT_VIDEO_PERMISSION" in dec.failure_reasons


def test_adv_2_licensed_annotation_but_unclear_pose_feature_provenance(registry):
    # Annotation CSV alone without explicit pose/feature provenance MUST be blocked
    no_feat = registry.evaluate_sample(
        {"sample_id": "adv_feat_1", "dataset_source": "ISL-FS-Dense", "video_ref": "0xG_XhIVARk_seg000"},
        target_task="fingerspelling_ctc",
    )
    assert no_feat.annotation_use_eligibility == "ELIGIBLE_WITH_RESTRICTIONS"
    assert no_feat.feature_use_eligibility == "BLOCKED"
    assert no_feat.training_eligibility_decision == "BLOCKED"
    assert "MISSING_OR_UNVERIFIED_FEATURE_PROVENANCE" in no_feat.failure_reasons

    # Paired with GloSL pose source, still blocked unless segment-to-pose timestamps aligned
    unaligned_feat = registry.evaluate_sample(
        {
            "sample_id": "adv_feat_2",
            "dataset_source": "ISL-FS-Dense",
            "feature_source": "GloSL_ISL_Mirror",
            "video_ref": "0xG_XhIVARk_seg000",
            "feature_alignment_verified": False,
        },
        target_task="fingerspelling_ctc",
    )
    assert unaligned_feat.feature_use_eligibility == "BLOCKED"
    assert "UNALIGNED_SEGMENT_TO_POSE_TIMESTAMPS" in unaligned_feat.failure_reasons


def test_adv_3_identical_youtube_id_conflicting_splits_quarantined(registry):
    row = {
        "sample_id": "gf75BherMuQ_seg000",
        "dataset_source": "ISL-FS-Dense",
        "feature_source": "GloSL_ISL_Mirror",
        "feature_alignment_verified": True,
        "video_ref": "gf75BherMuQ",
        "isl_fs_signer_split": "test",
        "isign_split": "train",
        "cross_dataset_split_conflict_flag": "True",
    }
    dec = registry.evaluate_sample(row, target_task="fingerspelling_ctc")
    assert dec.split_integrity_status == "QUARANTINED_CROSS_DATASET_SPLIT_CONFLICT"
    assert dec.training_eligibility_decision == "QUARANTINED"
    assert not dec.is_eligible
    assert "CROSS_DATASET_SPLIT_CONFLICT" in dec.failure_reasons


def test_adv_4_character_level_annotations_rejected_for_lexical_stage_a(registry):
    dec = registry.evaluate_sample(
        {
            "sample_id": "adv_char_stage_a",
            "dataset_source": "ISL-FS-Dense",
            "feature_source": "GloSL_ISL_Mirror",
            "feature_alignment_verified": True,
            "video_ref": "5J3Z5yoQhbM_seg000",
        },
        target_task="stage_a_ctc",
    )
    assert dec.training_eligibility_decision == "BLOCKED"
    assert "UNSUITABLE_FINGERSPELLING_CHARS_NOT_LEXICAL_WORD_CTC" in dec.methodological_suitability_status


def test_adv_5_non_commercial_annotation_with_unrestricted_feature_source(registry):
    dec = registry.evaluate_sample(
        {
            "sample_id": "adv_nc_ann",
            "dataset_source": "ISL-FS-Dense",
            "feature_source": "ISL-CSLTR",  # CC BY 4.0 feature source
            "feature_alignment_verified": True,
            "video_ref": "clip_01",
        },
        target_task="fingerspelling_ctc",
    )
    assert dec.is_eligible
    assert dec.non_commercial_only is True
    assert dec.commercial_use_allowed is False
    assert "NON_COMMERCIAL_ONLY" in dec.restriction_tags


def test_adv_6_non_commercial_feature_source_with_unrestricted_annotations(registry):
    dec = registry.evaluate_sample(
        {
            "sample_id": "adv_nc_feat",
            "dataset_source": "ISL-CSLTR",  # CC BY 4.0 annotation source
            "feature_source": "GloSL_ISL_Mirror",  # CC BY-NC 4.0 / public-nc-sa feature source
            "source_video_id": "5J3Z5yoQhbM",
            "isl_gloss": "HELLO YOU",
        },
        target_task="stage_a_ctc",
    )
    assert dec.annotation_use_eligibility == "ELIGIBLE"
    assert dec.feature_use_eligibility == "ELIGIBLE_WITH_RESTRICTIONS"
    assert dec.non_commercial_only is True
    assert dec.commercial_use_allowed is False
    assert "NON_COMMERCIAL_FEATURE_SOURCE" in dec.restriction_tags
    assert dec.requires_share_alike_review is True


def test_adv_7_cross_split_source_overlap_across_datasets(registry):
    records = [
        {
            "sample_id": "c_train",
            "dataset_source": "GloSL_ISL_Mirror",
            "video_ref": "7eHHrGZZufs--0",
            "split": "train",
        },
        {
            "sample_id": "fs_test",
            "dataset_source": "ISL-FS-Dense",
            "feature_source": "GloSL_ISL_Mirror",
            "feature_alignment_verified": True,
            "video_ref": "7eHHrGZZufs_seg000",
            "split": "test",
        },
    ]
    with pytest.raises(GovernanceViolationError):
        registry.validate_manifest_for_release(records, target_task="visual_pretraining_sign_clip", strict=True)

    elig, rep = registry.validate_manifest_for_release(records, target_task="visual_pretraining_sign_clip", strict=False)
    assert len(elig) == 0
    assert "yt_video:7eHHrGZZufs" in rep.cross_split_source_video_leaks
    assert rep.quarantined_count >= 1


def test_adv_8_manual_approval_cannot_bypass_unresolved_rights_or_split_conflict(registry):
    for row, task in [
        (
            {
                "sample_id": "m_yt",
                "dataset_source": "iSign_Human_Glossed_Pilot_Planned",
                "video_ref": "5J3Z5yoQhbM",
                "youtube_oembed_status": 200,
                "isl_gloss": "TEST",
            },
            "stage_a_ctc",
        ),
        (
            {
                "sample_id": "m_split",
                "dataset_source": "ISL-FS-Dense",
                "feature_source": "GloSL_ISL_Mirror",
                "feature_alignment_verified": True,
                "video_ref": "gf75BherMuQ",
                "isl_fs_signer_split": "test",
                "isign_split": "train",
            },
            "fingerspelling_ctc",
        ),
    ]:
        dec = registry.evaluate_sample(
            row,
            target_task=task,
            manual_override_requested=True,
            manual_override_reason="Researcher attempted manual bypass",
        )
        assert not dec.is_eligible
        assert dec.manual_override_rejected is True
        assert any(
            code in dec.failure_reasons
            for code in (
                "MANUAL_OVERRIDE_CANNOT_OVERRIDE_LEGAL_RESTRICTIONS",
                "MANUAL_OVERRIDE_CANNOT_OVERRIDE_SPLIT_CONFLICT",
            )
        )


def test_adv_9_derived_features_missing_source_license_provenance_blocked(registry):
    dec = registry.evaluate_sample(
        {
            "sample_id": "adv_missing_prov",
            "dataset_source": "ISL-CSLTR",
            "source_video_id": "clip_01",
            "isl_gloss": "HELLO",
            "derived_feature_provenance": {"origin_entry_id": "ISL-CSLTR"},  # missing inherited_license & origin_provenance_ref
        },
        target_task="stage_a_ctc",
    )
    assert dec.feature_use_eligibility == "BLOCKED"
    assert dec.training_eligibility_decision == "BLOCKED"
    assert "DERIVED_FEATURE_MISSING_SOURCE_PROVENANCE" in dec.failure_reasons


def test_adv_10_checkpoint_provenance_captures_mixed_license_conditions(registry):
    d1 = registry.evaluate_sample(
        {"sample_id": "s_ccby", "dataset_source": "ISL-CSLTR", "source_video_id": "v1", "isl_gloss": "HELLO"},
        target_task="visual_pretraining_sign_clip",
    )
    d2 = registry.evaluate_sample(
        {
            "sample_id": "s_fs",
            "dataset_source": "ISL-FS-Dense",
            "feature_source": "GloSL_ISL_Mirror",
            "feature_alignment_verified": True,
            "video_ref": "0xG_XhIVARk_seg000",
        },
        target_task="fingerspelling_ctc",
    )
    d3 = registry.evaluate_sample(
        {
            "sample_id": "s_sa",
            "dataset_source": "iSign_Official_ExplorationLab",
            "video_ref": "abc123def45",
            "written_approval_verified": True,
            "written_approval_reference": "HF-GATED-OK",
        },
        target_task="visual_pretraining_sign_clip",
    )
    ckpt = build_checkpoint_provenance_record("mixed_ckpt", "multi_track", [d1, d2, d3], registry)
    assert ckpt["mixed_license_conditions_present"] is True
    assert "MIXED_LICENSE_CONDITIONS_RECONCILIATION_REQUIRED" in ckpt["model_weight_review_reasons"]
    assert "NON_COMMERCIAL_TRAINING_DATA_PRESENT" in ckpt["model_weight_review_reasons"]
    assert "SHARE_ALIKE_PROPAGATION_REVIEW_REQUIRED" in ckpt["model_weight_review_reasons"]
    assert ckpt["weights_license_inherited_assumed"] is False
    assert ckpt["weights_escape_source_license_assumed"] is False
    assert ckpt["model_weight_distribution_status"] == "SEPARATE_LEGAL_REVIEW_REQUIRED"


def test_real_46_isl_fs_dense_segments_quarantine_and_blocking(registry):
    fs_csv = PROJECT_ROOT / "datasets/metadata/p12_12/isl_fs_dense_overlap_manifest.csv"
    with fs_csv.open("r", encoding="utf-8", newline="") as f:
        rows = []
        for row in csv.DictReader(f):
            r = dict(row)
            r["sample_id"] = row["isl_fs_uid"]
            r["dataset_source"] = "ISL-FS-Dense"
            r["feature_source"] = "GloSL_ISL_Mirror"
            r["split"] = row["isl_fs_signer_split"]
            rows.append(r)

    elig, rep = registry.validate_manifest_for_release(rows, target_task="fingerspelling_ctc", strict=False)
    assert rep.total_samples == 46
    assert rep.quarantined_count == 15  # 7 conflicting videos / 15 segments quarantined
    assert len(elig) == 0  # remaining 31 blocked cleanly because segment-to-GloSL timestamps are unaligned (0 start/end in m5k)
    assert rep.failure_reason_counts.get("CROSS_DATASET_SPLIT_CONFLICT") == 15
    assert rep.failure_reason_counts.get("UNALIGNED_SEGMENT_TO_POSE_TIMESTAMPS") == 46
