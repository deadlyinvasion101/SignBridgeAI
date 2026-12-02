"""Phase 12.13 Governance Integration Tests.

Verifies all mandatory governance requirements backed strictly by:
  datasets/metadata/p12_12/dataset_source_license_and_policy_register_v2_p12_12_1.csv
"""

from pathlib import Path
import sys
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational import (
    AUTHORITATIVE_REGISTER_REL,
    ConversationalPilotDataset,
    GovernanceRegistry,
    GovernanceViolationError,
    SupersededRegisterError,
    build_checkpoint_provenance_record,
    build_derived_feature_provenance,
    canonicalize_source_video_key,
)
from SignBridgeAI.src.continuous_translation import (
    ContinuousSignDataset,
    ContinuousTranslationConfig,
    WordTokenizer,
)


@pytest.fixture
def registry() -> GovernanceRegistry:
    return GovernanceRegistry()


def test_authoritative_v2_register_used_and_superseded_p12_12_rejected(registry):
    import csv

    assert registry.register_path == (PROJECT_ROOT / AUTHORITATIVE_REGISTER_REL)
    assert len(registry.entries) == 16
    assert registry.get_entry("ISL-CSLTR").exact_license_and_version.startswith("CC BY 4.0")
    assert registry.get_entry("ISLVT").exact_license_and_version.startswith("CC BY 4.0")
    assert registry.get_entry("INCLUDE").exact_license_and_version.startswith("CC BY 4.0")

    # Verify zero CSV column-shift / unquoted-comma errors across all 3 governance CSVs
    d = PROJECT_ROOT / "datasets/metadata/p12_12"
    for fname in (
        "dataset_source_license_and_policy_register_v2_p12_12_1.csv",
        "governance_row_correction_report_p12_12_1.csv",
        "unresolved_rights_and_approval_register.csv",
    ):
        with (d / fname).open("r", encoding="utf-8", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f), start=2):
                assert None not in row, f"{fname} row {idx} has overflow columns!"
                assert all(v is not None for v in row.values()), f"{fname} row {idx} missing columns!"

    superseded = PROJECT_ROOT / "datasets/metadata/p12_12/dataset_source_license_and_policy_register.csv"
    assert superseded.exists()
    with pytest.raises(SupersededRegisterError):
        GovernanceRegistry(register_path=superseded)


def test_requirement_1_missing_source_or_provenance_blocked(registry):
    no_src = registry.evaluate_sample(
        {"sample_id": "s1", "source_video_id": "v1.mp4", "isl_gloss": "HELLO"},
        target_task="stage_a_ctc",
    )
    assert not no_src.is_eligible
    assert "MISSING_DATASET_SOURCE" in no_src.failure_reasons

    no_prov = registry.evaluate_sample(
        {"sample_id": "s2", "dataset_source": "isl_csltr", "isl_gloss": "HELLO"},
        target_task="stage_a_ctc",
    )
    assert not no_prov.is_eligible
    assert "MISSING_PROVENANCE_REF" in no_prov.failure_reasons


def test_requirement_2_3_written_approval_required_stays_blocked(registry):
    blocked = registry.evaluate_sample(
        {"sample_id": "fd1", "dataset_source": "fdmse_isl", "source_video_id": "sign01_v1.mp4"},
        target_task="isolated_visual_pretraining",
    )
    assert blocked.license_permission_status == "INSTITUTIONAL_EULA_REQUIRED"
    assert blocked.written_access_approval_status == "BLOCKED_WRITTEN_APPROVAL_REQUIRED"
    assert blocked.methodological_suitability_status == "SUITABLE_MULTI_VIEW_20_NATIVE_DEAF"
    assert blocked.training_eligibility_decision == "BLOCKED"
    assert "WRITTEN_APPROVAL_REQUIRED" in blocked.failure_reasons

    # Once recorded written approval is provided, legal approval & NC restriction both attach
    approved = registry.evaluate_sample(
        {
            "sample_id": "fd2",
            "dataset_source": "fdmse_isl",
            "source_video_id": "sign01_v1.mp4",
            "written_approval_verified": True,
            "written_approval_reference": "RKMVERI-EULA-2026-001",
        },
        target_task="isolated_visual_pretraining",
    )
    assert approved.written_access_approval_status == "APPROVED_RECORDED"
    assert approved.non_commercial_only is True
    assert approved.commercial_use_allowed is False
    assert approved.training_eligibility_decision == "ELIGIBLE_WITH_RESTRICTIONS"


def test_requirement_4_unresolved_third_party_rights_and_oembed_blocked(registry):
    yt_pilot = registry.evaluate_sample(
        {
            "sample_id": "yp1",
            "dataset_source": "isign_human_glossed_pilot_planned",
            "video_ref": "5J3Z5yoQhbM",
            "youtube_oembed_status": 200,
            "isl_gloss": "GOVERNMENT DECISION",
        },
        target_task="stage_a_ctc",
    )
    assert yt_pilot.third_party_rights_status == "BLOCKED_UNRESOLVED_THIRD_PARTY_RIGHTS"
    assert yt_pilot.training_eligibility_decision == "BLOCKED"
    assert "UNRESOLVED_THIRD_PARTY_RIGHTS" in yt_pilot.failure_reasons
    assert "YOUTUBE_OEMBED_HTTP200_NOT_VIDEO_PERMISSION" in yt_pilot.failure_reasons

    ish_vid = registry.evaluate_sample(
        {"sample_id": "ish1", "dataset_source": "ISH_NEWS_Original_Broadcast_Videos", "video_ref": "news_01"},
        target_task="video_to_english_cslt",
    )
    assert ish_vid.third_party_rights_status == "BLOCKED_REDISTRIBUTION_PROHIBITED"
    assert ish_vid.training_eligibility_decision == "BLOCKED"


def test_requirement_5_non_commercial_restriction_propagated(registry):
    # Note P12.13.1: ISL-FS-Dense annotations alone lack feature provenance unless paired with verified feature source
    fs_sample = registry.evaluate_sample(
        {
            "sample_id": "fs1",
            "dataset_source": "ISL-FS-Dense",
            "video_ref": "5J3Z5yoQhbM_seg000",
            "feature_source": "GloSL_ISL_Mirror",
            "feature_alignment_verified": True,
        },
        target_task="fingerspelling_ctc",
    )
    assert fs_sample.annotation_use_eligibility == "ELIGIBLE_WITH_RESTRICTIONS"
    assert fs_sample.feature_use_eligibility == "ELIGIBLE_WITH_RESTRICTIONS"
    assert fs_sample.is_eligible
    assert fs_sample.non_commercial_only is True
    assert fs_sample.commercial_use_allowed is False
    assert "NON_COMMERCIAL_ONLY" in fs_sample.restriction_tags

    glosl_clip = registry.evaluate_sample(
        {"sample_id": "gl1", "dataset_source": "GloSL_ISL_Mirror", "video_ref": "5J3Z5yoQhbM"},
        target_task="visual_pretraining_sign_clip",
    )
    assert glosl_clip.is_eligible
    assert glosl_clip.non_commercial_only is True
    assert glosl_clip.provenance_metadata["non_commercial_only"] is True


def test_requirement_6_native_signer_consent_and_ethics_gating(registry):
    pending = registry.evaluate_sample(
        {
            "sample_id": "np1",
            "dataset_source": "Native_Signer_Pilot_Planned",
            "source_video_id": "signer01_p01_take1.mp4",
            "isl_gloss": "HELLO YOU HOW",
        },
        target_task="stage_a_ctc",
    )
    assert pending.participant_consent_status == "BLOCKED_CONSENT_OR_ETHICS_PENDING"
    assert pending.methodological_suitability_status == "SUITABLE"
    assert pending.training_eligibility_decision == "BLOCKED"
    assert "PARTICIPANT_CONSENT_NOT_VERIFIED" in pending.failure_reasons
    assert "INSTITUTIONAL_ETHICS_APPROVAL_REQUIRED" in pending.failure_reasons

    verified = registry.evaluate_sample(
        {
            "sample_id": "np2",
            "dataset_source": "Native_Signer_Pilot_Planned",
            "source_video_id": "signer01_p01_take1.mp4",
            "isl_gloss": "HELLO YOU HOW",
            "participant_consent_verified": True,
            "institutional_ethics_approved": True,
            "face_free_verified": True,
        },
        target_task="stage_a_ctc",
    )
    assert verified.participant_consent_status == "VERIFIED_CONSENT_AND_ETHICS"
    assert verified.training_eligibility_decision == "ELIGIBLE_WITH_RESTRICTIONS"
    assert verified.non_commercial_only is True


def test_distinguishes_licensed_from_methodologically_suitable(registry):
    # INCLUDE is CC BY 4.0 (legally cleared), yet methodologically unsuitable for continuous CTC
    inc_ctc = registry.evaluate_sample(
        {"sample_id": "inc1", "dataset_source": "INCLUDE", "rel_video_path": "Greetings/Hello.MOV"},
        target_task="stage_a_ctc",
    )
    assert inc_ctc.license_permission_status == "PERMISSIVE_CC_BY_4_0"
    assert inc_ctc.written_access_approval_status == "NOT_REQUIRED"
    assert inc_ctc.methodological_suitability_status == "UNSUITABLE_ISOLATED_LEXICON_NOT_CONTINUOUS_CTC"
    assert inc_ctc.training_eligibility_decision == "BLOCKED"

    # INCLUDE IS eligible for isolated visual pretraining
    inc_iso = registry.evaluate_sample(
        {"sample_id": "inc2", "dataset_source": "INCLUDE", "rel_video_path": "Greetings/Hello.MOV"},
        target_task="isolated_visual_pretraining",
    )
    assert inc_iso.training_eligibility_decision == "ELIGIBLE"

    # GloSL pose cache is NC-licensed & usable for Sign-CLIP, yet unsuitable for Stage A CTC (0 gloss)
    gl_ctc = registry.evaluate_sample(
        {"sample_id": "gl2", "dataset_source": "GloSL_ISL_Mirror", "video_ref": "5J3Z5yoQhbM"},
        target_task="stage_a_ctc",
    )
    assert gl_ctc.license_permission_status == "NON_COMMERCIAL_CC_BY_NC_4_0"
    assert gl_ctc.methodological_suitability_status == "UNSUITABLE_MISSING_ORDERED_GLOSS_AND_SIGNER_ID"
    assert gl_ctc.training_eligibility_decision == "BLOCKED"


def test_requirement_7_derived_feature_provenance_inheritance(registry):
    dec = registry.evaluate_sample(
        {"sample_id": "gl1", "dataset_source": "GloSL_ISL_Mirror", "video_ref": "BC1eDWKCSpQ_w"},
        target_task="visual_pretraining_sign_clip",
    )
    prov = build_derived_feature_provenance(
        sample_id="gl1",
        decision=dec,
        register_entry=registry.get_entry("GloSL_ISL_Mirror"),
        feature_path="datasets/continuous_isl/processed/BC1eDWKCSpQ_w.npy",
        face_free_verified=True,
    )
    assert prov["origin_entry_id"] == "GloSL_ISL_Mirror"
    assert prov["non_commercial_only"] is True
    assert prov["commercial_use_allowed"] is False
    assert prov["canonical_source_video_key"] == "yt_video:BC1eDWKCSpQ"
    assert prov["face_free_verified"] is True
    assert "NON_COMMERCIAL_ONLY" in prov["restriction_tags"]


def test_requirement_8_9_cross_dataset_dedup_and_strict_release_gate(registry):
    # Same underlying YouTube video (5J3Z5yoQhbM) appearing across GloSL and ISL-FS-Dense in conflicting splits
    assert canonicalize_source_video_key("5J3Z5yoQhbM--0", "GloSL_ISL_Mirror") == "yt_video:5J3Z5yoQhbM"
    assert canonicalize_source_video_key("5J3Z5yoQhbM_seg000", "ISL-FS-Dense") == "yt_video:5J3Z5yoQhbM"

    records = [
        {
            "sample_id": "gl_ok",
            "dataset_source": "GloSL_ISL_Mirror",
            "video_ref": "5J3Z5yoQhbM--0",
            "split": "train",
        },
        {
            "sample_id": "fs_leak",
            "dataset_source": "ISL-FS-Dense",
            "video_ref": "5J3Z5yoQhbM_seg000",
            "split": "test",
        },
        {
            "sample_id": "csltr_ok",
            "dataset_source": "isl_csltr",
            "source_video_id": "are_you_free_today_1",
            "isl_gloss": "YOU FREE TODAY",
            "is_ctc_valid": True,
            "split": "train",
        },
    ]

    with pytest.raises(GovernanceViolationError):
        registry.validate_manifest_for_release(
            records,
            target_task="visual_pretraining_sign_clip",
            strict=True,
        )

    eligible, report = registry.validate_manifest_for_release(
        records,
        target_task="visual_pretraining_sign_clip",
        strict=False,
    )
    assert "yt_video:5J3Z5yoQhbM" in report.cross_dataset_duplicate_video_keys
    assert "yt_video:5J3Z5yoQhbM" in report.cross_split_source_video_leaks
    assert all(r["sample_id"] == "csltr_ok" for r in eligible)
    assert report.blocked_count == 2


def test_requirement_10_manual_override_cannot_waive_legal_restrictions(registry):
    for row, task in [
        ({"sample_id": "fd", "dataset_source": "FDMSE-ISL", "source_video_id": "v1"}, "isolated_visual_pretraining"),
        ({"sample_id": "yt", "dataset_source": "iSign_Human_Glossed_Pilot_Planned", "video_ref": "5J3Z5yoQhbM", "isl_gloss": "A"}, "stage_a_ctc"),
        ({"sample_id": "np", "dataset_source": "Native_Signer_Pilot_Planned", "source_video_id": "v2", "isl_gloss": "A"}, "stage_a_ctc"),
    ]:
        dec = registry.evaluate_sample(
            row,
            target_task=task,
            manual_override_requested=True,
            manual_override_reason="Force allow for quick experiment",
        )
        assert dec.training_eligibility_decision == "BLOCKED"
        assert dec.manual_override_rejected is True
        assert "MANUAL_OVERRIDE_CANNOT_OVERRIDE_LEGAL_RESTRICTIONS" in dec.failure_reasons


def test_checkpoint_provenance_never_assumes_license_inheritance_or_escape(registry):
    eligible, _ = registry.validate_manifest_for_release(
        [
            {"sample_id": "c1", "dataset_source": "isl_csltr", "source_video_id": "s1", "split": "train"},
            {"sample_id": "g1", "dataset_source": "GloSL_ISL_Mirror", "video_ref": "0xG_XhIVARk", "split": "train"},
        ],
        target_task="visual_pretraining_sign_clip",
        strict=True,
    )
    # Re-evaluate eligible decisions to construct provenance record
    decs = [registry.evaluate_sample(r, target_task="visual_pretraining_sign_clip") for r in eligible]
    ckpt_prov = build_checkpoint_provenance_record("test_ckpt_v1", "visual_pretraining_sign_clip", decs, registry)
    assert ckpt_prov["weights_license_inherited_assumed"] is False
    assert ckpt_prov["weights_escape_source_license_assumed"] is False
    assert ckpt_prov["model_weight_distribution_status"] == "SEPARATE_LEGAL_REVIEW_REQUIRED"
    assert "GloSL_ISL_Mirror" in ckpt_prov["non_commercial_sources_present"]


def test_dataset_classes_enforce_governance_and_attach_provenance(registry):
    # ConversationalPilotDataset defaults to enforce_governance=True using v2 register
    pilot_manifest = PROJECT_ROOT / "datasets/metadata/conversational_pilot_manifest.csv"
    ds = ConversationalPilotDataset(pilot_manifest, split="train")
    assert ds.governance_report is not None
    assert ds.governance_report.register_sha256 == registry.register_sha256
    assert len(ds) > 0
    item = ds[0]
    assert item["derived_feature_provenance"]["origin_entry_id"] in {"ISL-CSLTR", "ISLVT"}
    assert item["derived_feature_provenance"]["face_free_verified"] is True

    # ContinuousSignDataset enforces governance cleanly when opted-in
    tok = WordTokenizer()
    tok.build_vocab(["hello world"])
    cfg = ContinuousTranslationConfig()
    df = pd.DataFrame([
        {
            "id": "unverified_clip",
            "split": "train",
            "text": "hello world",
            "video_ref": "5J3Z5yoQhbM",
            "dataset_source": "iSign_Human_Glossed_Pilot_Planned",
        }
    ])
    cds = ContinuousSignDataset(
        df,
        tok,
        config=cfg,
        enforce_governance=True,
        target_task="video_to_english_cslt",
        strict_governance=False,
    )
    assert cds.governance_report is not None
    assert cds.governance_report.blocked_count == 1
    assert len(cds) == 0
