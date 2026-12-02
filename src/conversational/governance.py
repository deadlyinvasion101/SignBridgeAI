"""SignBridge AI — Authoritative Dataset Governance, Provenance & Eligibility Engine (P12.13).

Enforces the corrected governance register:
  datasets/metadata/p12_12/dataset_source_license_and_policy_register_v2_p12_12_1.csv

Separates and evaluates independently:
  1. License permissions
  2. Written access approval
  3. Third-party video rights
  4. Participant consent & ethics approval
  5. Methodological suitability for the requested task
  6. Final training eligibility decision and structured failure reasons

Manual overrides are explicitly prohibited from bypassing legal, third-party,
written-approval, or participant-consent requirements.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
AUTHORITATIVE_REGISTER_REL = Path(
    "datasets/metadata/p12_12/dataset_source_license_and_policy_register_v2_p12_12_1.csv"
)
SUPERSEDED_REGISTER_FILENAMES = {
    "dataset_source_license_and_policy_register.csv",
}

VALID_TARGET_TASKS = {
    "stage_a_ctc",
    "stage_b_gloss_to_english",
    "isolated_visual_pretraining",
    "visual_pretraining_sign_clip",
    "fingerspelling_ctc",
    "video_to_english_cslt",
}

REQUIRED_REGISTER_COLUMNS = {
    "entry_id",
    "dataset_family",
    "asset_subcomponent",
    "dataset_title",
    "dataset_creators",
    "source_url",
    "doi_or_record_id",
    "exact_license_and_version",
    "official_license_url",
    "required_citation",
    "modification_disclosure_requirements",
    "local_asset_scope",
    "last_verified_date",
    "rights_clearance_status",
    "trained_model_weights_review_flag",
    "license_prohibitions",
    "access_conditions",
    "third_party_rights_conditions",
    "participant_consent_conditions",
    "methodological_guardrails",
}

# Maps canonical aliases in manifests or dataset scripts to exact v2 entry_id keys.
SOURCE_ALIASES: Dict[str, str] = {
    "isl-csltr": "ISL-CSLTR",
    "isl_csltr": "ISL-CSLTR",
    "csltr": "ISL-CSLTR",
    "islvt": "ISLVT",
    "include": "INCLUDE",
    "include-50": "INCLUDE",
    "include50": "INCLUDE",
    "include-263": "INCLUDE",
    "include263": "INCLUDE",
    "include263_shared_fetch": "INCLUDE",
    "pilot25": "INCLUDE",
    "pilot25_local": "INCLUDE",
    "isl-fs-dense": "ISL-FS-Dense",
    "isl_fs_dense": "ISL-FS-Dense",
    "isl-fs": "ISL-FS-Dense",
    "isl_fs": "ISL-FS-Dense",
    "isl_fingerspelling": "ISL-FS-Dense",
    "isign_official": "iSign_Official_ExplorationLab",
    "isign_official_explorationlab": "iSign_Official_ExplorationLab",
    "exploration-lab/isign": "iSign_Official_ExplorationLab",
    "glosl_isl_mirror": "GloSL_ISL_Mirror",
    "glosl_isl": "GloSL_ISL_Mirror",
    "glosl": "GloSL_ISL_Mirror",
    "pedroodb/glosl-isl": "GloSL_ISL_Mirror",
    "isign_cached_pose": "GloSL_ISL_Mirror",
    "isign_raw_cached": "GloSL_ISL_Mirror",
    "isltranslate_cislr_github": "ISLTranslate_CISLR_GitHub",
    "isltranslate_github": "ISLTranslate_CISLR_GitHub",
    "exploration-lab/isltranslate": "ISLTranslate_CISLR_GitHub",
    "isign_human_glossed_pilot_planned": "iSign_Human_Glossed_Pilot_Planned",
    "isign_human_glossed_pilot": "iSign_Human_Glossed_Pilot_Planned",
    "isign_pilot": "iSign_Human_Glossed_Pilot_Planned",
    "fdmse-isl": "FDMSE-ISL",
    "fdmse_isl": "FDMSE-ISL",
    "fdmse": "FDMSE-ISL",
    "ish_news_article": "ISH_NEWS_Article",
    "ish_news_derived_annotations": "ISH_NEWS_Derived_Annotations",
    "ish_news_splits_and_timestamps": "ISH_NEWS_Splits_and_timestamps",
    "ish_news_preprocessing_scripts": "ISH_NEWS_Preprocessing_Scripts",
    "ish_news_original_broadcast_videos": "ISH_NEWS_Original_Broadcast_Videos",
    "ish_news_derived_video_features": "ISH_NEWS_Derived_Video_Features",
    "native_signer_pilot_planned": "Native_Signer_Pilot_Planned",
    "native_signer_pilot_p12_12": "Native_Signer_Pilot_Planned",
    "native_pilot_v1": "Native_Signer_Pilot_Planned",
}

# Explicit task suitability rules per register entry (independent of legal clearance).
ENTRY_TASK_SUITABILITY: Dict[str, Dict[str, str]] = {
    "ISL-CSLTR": {
        "stage_a_ctc": "SUITABLE",
        "stage_b_gloss_to_english": "SUITABLE",
        "isolated_visual_pretraining": "SUITABLE_IF_EXTRACTED",
        "visual_pretraining_sign_clip": "SUITABLE",
        "fingerspelling_ctc": "UNSUITABLE_LEXICAL_CORPUS",
        "video_to_english_cslt": "SUITABLE",
    },
    "ISLVT": {
        "stage_a_ctc": "SUITABLE_WITH_SINGLE_SIGNER_CAVEAT",
        "stage_b_gloss_to_english": "SUITABLE",
        "isolated_visual_pretraining": "UNSUITABLE_CONTINUOUS_CORPUS",
        "visual_pretraining_sign_clip": "SUITABLE_WITH_SINGLE_SIGNER_CAVEAT",
        "fingerspelling_ctc": "UNSUITABLE_LEXICAL_CORPUS",
        "video_to_english_cslt": "SUITABLE_WITH_SINGLE_SIGNER_CAVEAT",
    },
    "INCLUDE": {
        "stage_a_ctc": "UNSUITABLE_ISOLATED_LEXICON_NOT_CONTINUOUS_CTC",
        "stage_b_gloss_to_english": "UNSUITABLE_SINGLE_WORD_NO_SENTENCES",
        "isolated_visual_pretraining": "SUITABLE_VIDEO_DISJOINT_ONLY",
        "visual_pretraining_sign_clip": "SUITABLE_ISOLATED_LEXICON",
        "fingerspelling_ctc": "UNSUITABLE_LEXICAL_CORPUS",
        "video_to_english_cslt": "UNSUITABLE_ISOLATED_LEXICON",
    },
    "ISL-FS-Dense": {
        "stage_a_ctc": "UNSUITABLE_FINGERSPELLING_CHARS_NOT_LEXICAL_WORD_CTC",
        "stage_b_gloss_to_english": "UNSUITABLE_CHARACTER_STRINGS_ONLY",
        "isolated_visual_pretraining": "UNSUITABLE_SUB_SIGN_FINGERSPELLING",
        "visual_pretraining_sign_clip": "SUITABLE_HANDSHAPE_ALIGNMENT",
        "fingerspelling_ctc": "SUITABLE",
        "video_to_english_cslt": "UNSUITABLE_FINGERSPELLING_ONLY",
    },
    "iSign_Official_ExplorationLab": {
        "stage_a_ctc": "UNSUITABLE_NO_VERIFIED_ORDERED_ISL_GLOSS",
        "stage_b_gloss_to_english": "UNSUITABLE_NO_VERIFIED_ORDERED_ISL_GLOSS",
        "isolated_visual_pretraining": "UNSUITABLE_CONTINUOUS_CORPUS",
        "visual_pretraining_sign_clip": "SUITABLE",
        "fingerspelling_ctc": "UNSUITABLE_NO_CHAR_BOUNDARIES",
        "video_to_english_cslt": "SUITABLE",
    },
    "GloSL_ISL_Mirror": {
        "stage_a_ctc": "UNSUITABLE_MISSING_ORDERED_GLOSS_AND_SIGNER_ID",
        "stage_b_gloss_to_english": "UNSUITABLE_MISSING_ORDERED_GLOSS",
        "isolated_visual_pretraining": "UNSUITABLE_CONTINUOUS_CORPUS",
        "visual_pretraining_sign_clip": "SUITABLE",
        "fingerspelling_ctc": "UNSUITABLE_NO_CHAR_BOUNDARIES",
        "video_to_english_cslt": "SUITABLE",
    },
    "ISLTranslate_CISLR_GitHub": {
        "stage_a_ctc": "UNSUITABLE_TEXT_ONLY_NO_ORDERED_GLOSS",
        "stage_b_gloss_to_english": "UNSUITABLE_NO_ORDERED_GLOSS",
        "isolated_visual_pretraining": "UNSUITABLE_NO_LEXICAL_ISOLATED_CLIPS",
        "visual_pretraining_sign_clip": "SUITABLE_TEXT_SIDE_ONLY",
        "fingerspelling_ctc": "UNSUITABLE_NO_CHAR_BOUNDARIES",
        "video_to_english_cslt": "SUITABLE_WITH_UPSTREAM_ISIGN_MEDIA",
    },
    "iSign_Human_Glossed_Pilot_Planned": {
        "stage_a_ctc": "SUITABLE_ONLY_AFTER_VERIFIED_VIDEO_GLOSSING",
        "stage_b_gloss_to_english": "SUITABLE_ONLY_AFTER_VERIFIED_VIDEO_GLOSSING",
        "isolated_visual_pretraining": "UNSUITABLE_CONTINUOUS_CORPUS",
        "visual_pretraining_sign_clip": "SUITABLE",
        "fingerspelling_ctc": "UNSUITABLE_LEXICAL_GLOSS_PILOT",
        "video_to_english_cslt": "SUITABLE",
    },
    "FDMSE-ISL": {
        "stage_a_ctc": "UNSUITABLE_ISOLATED_LEXICON_NOT_CONTINUOUS_CTC",
        "stage_b_gloss_to_english": "UNSUITABLE_ISOLATED_WORDS_ONLY",
        "isolated_visual_pretraining": "SUITABLE_MULTI_VIEW_20_NATIVE_DEAF",
        "visual_pretraining_sign_clip": "SUITABLE",
        "fingerspelling_ctc": "UNSUITABLE_LEXICAL_CORPUS",
        "video_to_english_cslt": "UNSUITABLE_ISOLATED_WORDS_ONLY",
    },
    "ISH_NEWS_Article": {
        "stage_a_ctc": "UNSUITABLE_SCHOLARLY_ARTICLE_ONLY",
        "stage_b_gloss_to_english": "UNSUITABLE_SCHOLARLY_ARTICLE_ONLY",
        "isolated_visual_pretraining": "UNSUITABLE_SCHOLARLY_ARTICLE_ONLY",
        "visual_pretraining_sign_clip": "UNSUITABLE_SCHOLARLY_ARTICLE_ONLY",
        "fingerspelling_ctc": "UNSUITABLE_SCHOLARLY_ARTICLE_ONLY",
        "video_to_english_cslt": "UNSUITABLE_SCHOLARLY_ARTICLE_ONLY",
    },
    "ISH_NEWS_Derived_Annotations": {
        "stage_a_ctc": "UNSUITABLE_NO_MANUAL_ORDERED_ISL_GLOSSES",
        "stage_b_gloss_to_english": "UNSUITABLE_NO_ORDERED_ISL_GLOSSES",
        "isolated_visual_pretraining": "UNSUITABLE_NO_ISOLATED_CLIPS",
        "visual_pretraining_sign_clip": "SUITABLE_IF_RIGHTS_CLEARED",
        "fingerspelling_ctc": "UNSUITABLE_NO_CHAR_BOUNDARIES",
        "video_to_english_cslt": "SUITABLE_IF_RIGHTS_AND_FEATURES_CLEARED",
    },
    "ISH_NEWS_Splits_and_Timestamps": {
        "stage_a_ctc": "UNSUITABLE_CLIP_BOUNDARIES_WITHOUT_GLOSSES",
        "stage_b_gloss_to_english": "UNSUITABLE_NO_GLOSSES",
        "isolated_visual_pretraining": "UNSUITABLE_INDEX_ONLY",
        "visual_pretraining_sign_clip": "UNSUITABLE_INDEX_ONLY",
        "fingerspelling_ctc": "UNSUITABLE_INDEX_ONLY",
        "video_to_english_cslt": "AUXILIARY_SPLIT_INDEX_ONLY",
    },
    "ISH_NEWS_Preprocessing_Scripts": {
        "stage_a_ctc": "UNSUITABLE_CODE_ONLY_NOT_DATA",
        "stage_b_gloss_to_english": "UNSUITABLE_CODE_ONLY_NOT_DATA",
        "isolated_visual_pretraining": "UNSUITABLE_CODE_ONLY_NOT_DATA",
        "visual_pretraining_sign_clip": "UNSUITABLE_CODE_ONLY_NOT_DATA",
        "fingerspelling_ctc": "UNSUITABLE_CODE_ONLY_NOT_DATA",
        "video_to_english_cslt": "UNSUITABLE_CODE_ONLY_NOT_DATA",
    },
    "ISH_NEWS_Original_Broadcast_Videos": {
        "stage_a_ctc": "UNSUITABLE_NO_MANUAL_ORDERED_ISL_GLOSSES",
        "stage_b_gloss_to_english": "UNSUITABLE_NO_ORDERED_ISL_GLOSSES",
        "isolated_visual_pretraining": "UNSUITABLE_CONTINUOUS_BROADCAST",
        "visual_pretraining_sign_clip": "SUITABLE_IF_RIGHTS_CLEARED",
        "fingerspelling_ctc": "UNSUITABLE_UNSEGMENTED_BROADCAST",
        "video_to_english_cslt": "SUITABLE_IF_RIGHTS_CLEARED",
    },
    "ISH_NEWS_Derived_Video_Features": {
        "stage_a_ctc": "UNSUITABLE_NO_MANUAL_ORDERED_ISL_GLOSSES",
        "stage_b_gloss_to_english": "UNSUITABLE_NO_ORDERED_ISL_GLOSSES",
        "isolated_visual_pretraining": "UNSUITABLE_UNKNOWN_FEATURE_SCHEMA",
        "visual_pretraining_sign_clip": "UNSUITABLE_UNKNOWN_FEATURE_SCHEMA",
        "fingerspelling_ctc": "UNSUITABLE_UNKNOWN_FEATURE_SCHEMA",
        "video_to_english_cslt": "SUITABLE_IF_RIGHTS_AND_SCHEMA_CLEARED",
    },
    "Native_Signer_Pilot_Planned": {
        "stage_a_ctc": "SUITABLE",
        "stage_b_gloss_to_english": "SUITABLE",
        "isolated_visual_pretraining": "SUITABLE_IF_SEGMENTED",
        "visual_pretraining_sign_clip": "SUITABLE",
        "fingerspelling_ctc": "SUITABLE_IF_ANNOTATED",
        "video_to_english_cslt": "SUITABLE",
    },
}


class SupersededRegisterError(ValueError):
    """Raised when attempting to load the obsolete P12.12 register as truth."""


class GovernanceViolationError(ValueError):
    """Raised when blocked, unapproved, or cross-split leaking samples are released."""


@dataclass(frozen=True)
class RegisterEntry:
    """Single row from the authoritative P12.12.1 dataset governance register."""

    entry_id: str
    dataset_family: str
    asset_subcomponent: str
    dataset_title: str
    dataset_creators: str
    source_url: str
    doi_or_record_id: str
    exact_license_and_version: str
    official_license_url: str
    required_citation: str
    modification_disclosure_requirements: str
    local_asset_scope: str
    last_verified_date: str
    rights_clearance_status: str
    trained_model_weights_review_flag: str
    license_prohibitions: str
    access_conditions: str
    third_party_rights_conditions: str
    participant_consent_conditions: str
    methodological_guardrails: str

    @property
    def non_commercial_only(self) -> bool:
        lic = self.exact_license_and_version.lower()
        rcs = self.rights_clearance_status.lower()
        proh = self.license_prohibitions.lower()
        return (
            "by-nc" in lic
            or "non-commercial" in lic
            or "non_commercial_use_only" in rcs
            or "commercial use prohibited" in proh
            or "strictly non-commercial" in proh
        )

    @property
    def share_alike_required(self) -> bool:
        return "by-nc-sa" in self.exact_license_and_version.lower()

    @property
    def requires_written_approval(self) -> bool:
        rcs = self.rights_clearance_status.upper()
        return "WRITTEN_APPROVAL_REQUIRED" in rcs or "WRITTEN_OR_GATED_APPROVAL_REQUIRED" in rcs

    @property
    def has_unresolved_third_party_rights(self) -> bool:
        rcs = self.rights_clearance_status.upper()
        if "RIGHTS_CLARIFICATION_REQUIRED" in rcs:
            return True
        if self.entry_id in {
            "ISH_NEWS_Original_Broadcast_Videos",
            "ISH_NEWS_Derived_Video_Features",
            "ISH_NEWS_Derived_Annotations",
            "ISH_NEWS_Splits_and_Timestamps",
            "ISH_NEWS_Preprocessing_Scripts",
            "iSign_Human_Glossed_Pilot_Planned",
        }:
            return True
        return False

    @property
    def requires_participant_consent(self) -> bool:
        return "PARTICIPANT_CONSENT_PENDING" in self.rights_clearance_status.upper()


@dataclass
class SampleGovernanceDecision:
    """Structured multi-axis eligibility and provenance decision for one sample."""

    sample_id: str
    dataset_source_raw: str
    resolved_entry_id: Optional[str]
    provenance_ref: str
    canonical_source_video_key: str
    target_task: str

    # Six explicitly separated governance dimensions
    license_permission_status: str
    written_access_approval_status: str
    third_party_rights_status: str
    participant_consent_status: str
    methodological_suitability_status: str
    training_eligibility_decision: str  # "ELIGIBLE" | "ELIGIBLE_WITH_RESTRICTIONS" | "QUARANTINED" | "BLOCKED"

    # P12.13.1 component-level separated dimensions
    annotation_use_eligibility: str = "BLOCKED"
    underlying_video_permission_status: str = "BLOCKED_UNCLEARED_SOURCE_VIDEO"
    feature_source_entry_id: Optional[str] = None
    feature_use_eligibility: str = "BLOCKED"
    split_integrity_status: str = "PASSED"

    # Explicit metadata & restriction propagation
    commercial_use_allowed: bool = False
    non_commercial_only: bool = True
    requires_share_alike_review: bool = False
    manual_override_requested: bool = False
    manual_override_rejected: bool = False
    failure_reasons: List[str] = field(default_factory=list)
    methodological_warnings: List[str] = field(default_factory=list)
    restriction_tags: List[str] = field(default_factory=list)
    provenance_metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_eligible(self) -> bool:
        return self.training_eligibility_decision in {"ELIGIBLE", "ELIGIBLE_WITH_RESTRICTIONS"}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ManifestGovernanceReport:
    """Machine-readable batch eligibility report for a candidate dataset manifest."""

    target_task: str
    register_path: str
    register_sha256: str
    total_samples: int
    eligible_count: int
    eligible_with_restrictions_count: int
    blocked_count: int
    cross_dataset_duplicate_video_keys: Dict[str, List[str]]
    cross_split_source_video_leaks: Dict[str, List[str]]
    failure_reason_counts: Dict[str, int]
    non_commercial_sample_count: int
    eligible_sample_ids: List[str]
    blocked_samples: List[Dict[str, Any]]
    sample_decisions: List[Dict[str, Any]]
    checkpoint_provenance: Dict[str, Any]
    quarantined_count: int = 0
    quarantined_sample_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def canonicalize_source_video_key(
    provenance_ref: str,
    dataset_entry_id: Optional[str] = None,
    row: Optional[Mapping[str, Any]] = None,
) -> str:
    """Normalize underlying source-video identity across datasets for deduplication.

    Unifies YouTube IDs across GloSL/iSign/ISL-FS-Dense (stripping _w/_d/_eN,
    --clip, _segNNN, and full YouTube URLs), ISLVT physical recordings, and
    ISL-CSLTR sentence+signer clips.
    """
    ref = str(provenance_ref or "").strip()
    if not ref:
        return ""

    # Extract YouTube ID if URL provided
    yt_url_match = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", ref)
    if yt_url_match:
        return f"yt_video:{yt_url_match.group(1)}"

    # Strip ISL-FS segment suffix (_seg000) or GloSL clip suffix (--0, --12)
    base = re.sub(r"(--\d+|_seg\d+)$", "", ref)

    # Handle dictionary/example clip suffixes like BC1eDWKCSpQ_w or vnOTLize640_e2
    if re.fullmatch(r"[A-Za-z0-9_-]{11}_[wde]\d*", base):
        return f"yt_video:{base[:11]}"

    # Standard 11-char YouTube ID (used by iSign / GloSL / ISL-FS / ISH-NEWS YouTube refs)
    is_yt_family = dataset_entry_id in {
        "GloSL_ISL_Mirror",
        "iSign_Official_ExplorationLab",
        "ISLTranslate_CISLR_GitHub",
        "iSign_Human_Glossed_Pilot_Planned",
        "ISL-FS-Dense",
    }
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", base) and (is_yt_family or dataset_entry_id is None):
        return f"yt_video:{base}"

    if dataset_entry_id == "ISLVT":
        # Physical recording key normalized by filename stem (prevents front/side confusion while
        # allowing optional synchronized sentence checks via sentence_id).
        stem = Path(ref.replace("\\", "/")).stem.strip().lower()
        return f"islvt_recording:{stem}"

    if dataset_entry_id == "ISL-CSLTR":
        stem = Path(ref.replace("\\", "/")).stem.strip().lower()
        if row and row.get("sentence_id") and row.get("signer_id"):
            return f"isl_csltr:{row['sentence_id']}:{row['signer_id']}:{stem}"
        return f"isl_csltr:{stem}"

    norm = ref.replace("\\", "/").strip().lower()
    prefix = (dataset_entry_id or "source").lower()
    return f"{prefix}:{norm}"


def build_derived_feature_provenance(
    sample_id: str,
    decision: SampleGovernanceDecision,
    register_entry: RegisterEntry,
    feature_path: str = "",
    feature_schema_version: str = "SignBridgeAI_Conversational_300D_V2_Hybrid",
    face_free_verified: bool = True,
) -> Dict[str, Any]:
    """Attach inherited source license, restrictions, and provenance to derived feature artifacts."""
    return {
        "sample_id": sample_id,
        "derived_feature_path": feature_path,
        "feature_schema_version": feature_schema_version,
        "face_free_verified": bool(face_free_verified),
        "origin_entry_id": register_entry.entry_id,
        "origin_dataset_family": register_entry.dataset_family,
        "origin_source_url": register_entry.source_url,
        "origin_doi_or_record_id": register_entry.doi_or_record_id,
        "origin_provenance_ref": decision.provenance_ref,
        "canonical_source_video_key": decision.canonical_source_video_key,
        "inherited_license": register_entry.exact_license_and_version,
        "official_license_url": register_entry.official_license_url,
        "required_citation": register_entry.required_citation,
        "modification_disclosure_requirements": register_entry.modification_disclosure_requirements,
        "non_commercial_only": decision.non_commercial_only,
        "commercial_use_allowed": decision.commercial_use_allowed,
        "requires_share_alike_review": decision.requires_share_alike_review,
        "inherited_license_prohibitions": register_entry.license_prohibitions,
        "inherited_third_party_rights_conditions": register_entry.third_party_rights_conditions,
        "restriction_tags": list(decision.restriction_tags),
    }


def build_checkpoint_provenance_record(
    checkpoint_id: str,
    target_task: str,
    eligible_decisions: Sequence[SampleGovernanceDecision],
    registry: "GovernanceRegistry",
) -> Dict[str, Any]:
    """Record full training-data provenance for a checkpoint and flag weight licensing review.

    Inspects BOTH annotation sources and underlying feature sources so mixed
    license conditions (e.g. CC BY 4.0 + CC BY-NC 4.0 + CC BY-NC-SA 4.0) are
    explicitly captured. Never assumes trained weights inherit or escape dataset licenses.
    """
    counts_by_entry: Dict[str, int] = defaultdict(int)
    feature_counts_by_entry: Dict[str, int] = defaultdict(int)
    for d in eligible_decisions:
        if d.resolved_entry_id:
            counts_by_entry[d.resolved_entry_id] += 1
        f_eid = d.feature_source_entry_id or d.resolved_entry_id
        if f_eid:
            feature_counts_by_entry[f_eid] += 1

    all_involved_ids = sorted(set(counts_by_entry.keys()) | set(feature_counts_by_entry.keys()))
    sources_summary = []
    non_commercial_sources = []
    share_alike_sources = []
    custom_consent_sources = []
    distinct_licenses = set()

    for entry_id in all_involved_ids:
        entry = registry.get_entry(entry_id)
        distinct_licenses.add(entry.exact_license_and_version)
        if entry.non_commercial_only:
            non_commercial_sources.append(entry_id)
        if entry.share_alike_required or "public-nc-sa" in entry.exact_license_and_version.lower():
            share_alike_sources.append(entry_id)
        if entry.requires_participant_consent or entry_id == "Native_Signer_Pilot_Planned":
            custom_consent_sources.append(entry_id)
        sources_summary.append({
            "entry_id": entry_id,
            "annotation_sample_count": counts_by_entry.get(entry_id, 0),
            "feature_sample_count": feature_counts_by_entry.get(entry_id, 0),
            "exact_license_and_version": entry.exact_license_and_version,
            "official_license_url": entry.official_license_url,
            "non_commercial_only": entry.non_commercial_only,
            "share_alike_required": entry.share_alike_required,
            "trained_model_weights_review_flag": entry.trained_model_weights_review_flag,
        })

    mixed_license_conditions = len(distinct_licenses) > 1
    review_reasons = []
    if non_commercial_sources:
        review_reasons.append("NON_COMMERCIAL_TRAINING_DATA_PRESENT")
    if share_alike_sources:
        review_reasons.append("SHARE_ALIKE_PROPAGATION_REVIEW_REQUIRED")
    if mixed_license_conditions:
        review_reasons.append("MIXED_LICENSE_CONDITIONS_RECONCILIATION_REQUIRED")
    if custom_consent_sources:
        review_reasons.append("PARTICIPANT_CONSENT_AI_WEIGHT_SCOPE_REVIEW_REQUIRED")
    if not review_reasons and sources_summary:
        review_reasons.append("ATTRIBUTION_AND_MODIFICATION_DISCLOSURE_VERIFICATION_REQUIRED")

    return {
        "checkpoint_id": checkpoint_id,
        "target_task": target_task,
        "authoritative_register_path": str(registry.register_path),
        "authoritative_register_sha256": registry.register_sha256,
        "total_training_samples": len(eligible_decisions),
        "training_data_sources": sources_summary,
        "distinct_licenses_present": sorted(distinct_licenses),
        "mixed_license_conditions_present": mixed_license_conditions,
        "non_commercial_sources_present": non_commercial_sources,
        "share_alike_sources_present": share_alike_sources,
        "participant_consent_sources_present": custom_consent_sources,
        "weights_license_inherited_assumed": False,
        "weights_escape_source_license_assumed": False,
        "model_weight_distribution_status": "SEPARATE_LEGAL_REVIEW_REQUIRED",
        "model_weight_review_reasons": review_reasons,
    }


class GovernanceRegistry:
    """Authoritative governance validator backed strictly by the v2 P12.12.1 register."""

    def __init__(self, register_path: Optional[Union[str, Path]] = None):
        if register_path is None:
            resolved = PROJECT_ROOT / AUTHORITATIVE_REGISTER_REL
        else:
            p = Path(register_path)
            resolved = p if p.is_absolute() else (PROJECT_ROOT / p)

        # Explicitly reject obsolete P12.12 CSV as source of truth
        if resolved.name in SUPERSEDED_REGISTER_FILENAMES or (
            resolved.name != AUTHORITATIVE_REGISTER_REL.name
            and "p12_12_1" not in resolved.name.lower()
            and resolved.name.startswith("dataset_source_license_and_policy_register")
        ):
            raise SupersededRegisterError(
                f"Refusing superseded governance register '{resolved}'. "
                f"Must use authoritative v2 register '{AUTHORITATIVE_REGISTER_REL}'."
            )

        if not resolved.exists():
            raise FileNotFoundError(f"Authoritative governance register not found: {resolved}")

        raw_bytes = resolved.read_bytes()
        self.register_path = resolved
        self.register_sha256 = hashlib.sha256(raw_bytes).hexdigest()

        with resolved.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            missing_cols = REQUIRED_REGISTER_COLUMNS - fieldnames
            if missing_cols:
                raise ValueError(
                    f"Governance register missing required columns: {sorted(missing_cols)}"
                )
            rows = list(reader)
            for idx, row in enumerate(rows, start=2):
                if None in row or any(row[col] is None for col in REQUIRED_REGISTER_COLUMNS):
                    raise ValueError(
                        f"Malformed CSV row {idx} in '{resolved}': unquoted comma or column count mismatch."
                    )

        self.entries: Dict[str, RegisterEntry] = {}
        for row in rows:
            entry = RegisterEntry(**{k: str(row[k]) for k in REQUIRED_REGISTER_COLUMNS})
            self.entries[entry.entry_id] = entry

    def resolve_entry_id(
        self,
        dataset_source: Optional[str],
        row: Optional[Mapping[str, Any]] = None,
    ) -> Optional[str]:
        """Resolve a sample's dataset identifier to an authoritative v2 entry_id."""
        if dataset_source is None:
            return None
        raw = str(dataset_source).strip()
        if not raw or raw.lower() == "nan":
            return None
        if raw in self.entries:
            return raw

        norm = raw.lower()
        # Handle ambiguous plain "isign" conservatively: if sample explicitly declares a YouTube
        # gloss-annotation pilot without local cleared pose role, treat as planned pilot (blocked).
        if norm == "isign":
            if row:
                status = str(row.get("gloss_annotation_status", "")).lower()
                local_vid = str(row.get("local_raw_video_available", "")).lower()
                if "pending" in status or local_vid.startswith("false"):
                    return "iSign_Human_Glossed_Pilot_Planned"
            return "GloSL_ISL_Mirror"

        if norm in SOURCE_ALIASES:
            return SOURCE_ALIASES[norm]

        # Normalized alphanumeric match against entry_ids
        norm_key = re.sub(r"[^a-z0-9]+", "_", norm).strip("_")
        for eid in self.entries:
            eid_key = re.sub(r"[^a-z0-9]+", "_", eid.lower()).strip("_")
            if norm_key == eid_key:
                return eid
        return None

    def get_entry(self, entry_id: str) -> RegisterEntry:
        if entry_id not in self.entries:
            raise KeyError(f"Unknown governance entry_id: {entry_id}")
        return self.entries[entry_id]

    @staticmethod
    def _extract_provenance_ref(row: Mapping[str, Any]) -> str:
        for col in (
            "source_video_id",
            "video_ref",
            "original_video_ref",
            "youtube_base_id",
            "rel_video_path",
            "original_video_path",
            "video_id",
            "pose_file",
            "feature_path",
            "feature_path_v2",
            "feature_path_v1",
        ):
            val = row.get(col)
            if val is not None and str(val).strip() and str(val).strip().lower() != "nan":
                return str(val).strip()
        return ""

    @staticmethod
    def _is_truthy(val: Any) -> bool:
        if isinstance(val, bool):
            return val
        s = str(val or "").strip().lower()
        return s in {"true", "1", "yes", "approved", "verified"}

    @staticmethod
    def _classify_license_permission(entry: RegisterEntry) -> str:
        lic_lower = entry.exact_license_and_version.lower()
        if lic_lower.startswith("cc by 4.0"):
            return "PERMISSIVE_CC_BY_4_0"
        if lic_lower.startswith("cc by-nc-sa"):
            return "NON_COMMERCIAL_SHAREALIKE_GATED"
        if lic_lower.startswith("cc by-nc-nd"):
            return "NON_COMMERCIAL_NODERIVS_ARTICLE_ONLY"
        if lic_lower.startswith("cc by-nc") or "readme states cc by-nc 4.0" in lic_lower:
            return "NON_COMMERCIAL_CC_BY_NC_4_0"
        if "eula" in lic_lower or "institutionally approved" in lic_lower:
            return "INSTITUTIONAL_EULA_REQUIRED"
        if "all rights reserved" in lic_lower or "third-party copyright" in lic_lower:
            return "ALL_RIGHTS_RESERVED_THIRD_PARTY"
        if "participant consent" in lic_lower:
            return "CUSTOM_PARTICIPANT_CONSENT_NO_OSS"
        return "UNRESOLVED_LICENSE"

    def _evaluate_entry_access_and_consent(
        self,
        entry: RegisterEntry,
        row: Mapping[str, Any],
    ) -> Tuple[str, str, str, List[str], List[str]]:
        """Evaluate license, written approval, and consent permissions for one register entry."""
        reasons: List[str] = []
        restrictions: List[str] = []
        license_perm = self._classify_license_permission(entry)

        if entry.non_commercial_only:
            restrictions.append("NON_COMMERCIAL_ONLY")
        if entry.share_alike_required or "public-nc-sa" in entry.exact_license_and_version.lower():
            restrictions.append("SHARE_ALIKE_REVIEW_REQUIRED")
        if license_perm in {"UNRESOLVED_LICENSE", "ALL_RIGHTS_RESERVED_THIRD_PARTY"}:
            reasons.append(f"LICENSE_NOT_CLEARED:{license_perm}")

        if entry.requires_written_approval:
            has_written_approval = self._is_truthy(row.get("written_approval_verified")) and bool(
                str(row.get("written_approval_reference", "")).strip()
            )
            if has_written_approval:
                written_status = "APPROVED_RECORDED"
                restrictions.append(f"INSTITUTIONAL_APPROVAL:{row.get('written_approval_reference')}")
            else:
                written_status = "BLOCKED_WRITTEN_APPROVAL_REQUIRED"
                reasons.append("WRITTEN_APPROVAL_REQUIRED")
        else:
            written_status = "NOT_REQUIRED"

        if entry.requires_participant_consent:
            consent_ok = self._is_truthy(row.get("participant_consent_verified")) or (
                str(row.get("signer_consent_status", "")).strip().lower()
                in {"signed_informed_consent", "verified_signed_consent"}
            )
            ethics_ok = self._is_truthy(row.get("institutional_ethics_approved"))
            face_free_ok = True if "face_free_verified" not in row else self._is_truthy(row.get("face_free_verified"))
            if consent_ok and ethics_ok and face_free_ok:
                consent_status = "VERIFIED_CONSENT_AND_ETHICS"
                restrictions.append("PARTICIPANT_CONSENT_TERMS_ACTIVE")
            else:
                consent_status = "BLOCKED_CONSENT_OR_ETHICS_PENDING"
                if not consent_ok:
                    reasons.append("PARTICIPANT_CONSENT_NOT_VERIFIED")
                if not ethics_ok:
                    reasons.append("INSTITUTIONAL_ETHICS_APPROVAL_REQUIRED")
                if not face_free_ok:
                    reasons.append("FACE_FREE_PIPELINE_REQUIREMENT_VIOLATED")
        else:
            consent_status = "PUBLIC_OR_INSTITUTIONAL_CORPUS_TERMS"

        return license_perm, written_status, consent_status, reasons, restrictions

    def evaluate_sample(
        self,
        row: Mapping[str, Any],
        target_task: str = "stage_a_ctc",
        *,
        manual_override_requested: bool = False,
        manual_override_reason: str = "",
    ) -> SampleGovernanceDecision:
        """Evaluate a candidate sample independently across annotation, video, feature, task, and split gates."""
        if target_task not in VALID_TARGET_TASKS:
            raise ValueError(f"Unsupported target_task '{target_task}'. Valid: {sorted(VALID_TARGET_TASKS)}")

        sample_id = str(row.get("sample_id") or row.get("id") or row.get("isl_fs_uid") or "").strip()
        raw_source = str(row.get("entry_id") or row.get("dataset_source") or row.get("source_subset") or "").strip()
        provenance_ref = self._extract_provenance_ref(row)

        entry_id = self.resolve_entry_id(raw_source, row=row)
        failure_reasons: List[str] = []
        warnings: List[str] = []
        restrictions: List[str] = []

        if not raw_source or raw_source.lower() == "nan":
            failure_reasons.append("MISSING_DATASET_SOURCE")
        elif entry_id is None:
            failure_reasons.append(f"UNKNOWN_DATASET_SOURCE:{raw_source}")

        if not provenance_ref:
            failure_reasons.append("MISSING_PROVENANCE_REF")

        if entry_id is None:
            canon_key = canonicalize_source_video_key(provenance_ref, None, row=row)
            return SampleGovernanceDecision(
                sample_id=sample_id or "<missing_sample_id>",
                dataset_source_raw=raw_source or "<missing>",
                resolved_entry_id=None,
                provenance_ref=provenance_ref,
                canonical_source_video_key=canon_key,
                target_task=target_task,
                license_permission_status="UNKNOWN_SOURCE",
                written_access_approval_status="BLOCKED_UNKNOWN_SOURCE",
                third_party_rights_status="BLOCKED_UNKNOWN_SOURCE",
                participant_consent_status="BLOCKED_UNKNOWN_SOURCE",
                methodological_suitability_status="UNSUITABLE_UNKNOWN_SOURCE",
                training_eligibility_decision="BLOCKED",
                annotation_use_eligibility="BLOCKED",
                underlying_video_permission_status="BLOCKED_UNKNOWN_SOURCE",
                feature_source_entry_id=None,
                feature_use_eligibility="BLOCKED",
                split_integrity_status="BLOCKED_UNKNOWN_SOURCE",
                commercial_use_allowed=False,
                non_commercial_only=True,
                requires_share_alike_review=True,
                manual_override_requested=manual_override_requested,
                manual_override_rejected=manual_override_requested,
                failure_reasons=failure_reasons,
                methodological_warnings=warnings,
                restriction_tags=["UNKNOWN_SOURCE_BLOCKED"],
                provenance_metadata={},
            )

        entry = self.get_entry(entry_id)
        canon_key = canonicalize_source_video_key(
            provenance_ref,
            dataset_entry_id=entry.entry_id,
            row=row,
        )

        # --- Dimension A: Annotation Source License, Written Approval & Consent ---
        license_perm, written_status, consent_status, ann_reasons, ann_restr = (
            self._evaluate_entry_access_and_consent(entry, row)
        )
        failure_reasons.extend(ann_reasons)
        restrictions.extend(ann_restr)

        # --- Dimension B: Third-Party / Underlying Video Permission ---
        uses_raw_video = (
            self._is_truthy(row.get("requires_raw_video"))
            or self._is_truthy(row.get("requests_raw_video_download"))
            or self._is_truthy(row.get("video_download_required"))
        )
        third_party_cleared_flag = self._is_truthy(row.get("third_party_rights_cleared")) and bool(
            str(row.get("third_party_clearance_reference", "")).strip()
        )
        if entry.has_unresolved_third_party_rights and not third_party_cleared_flag:
            if entry.entry_id == "ISH_NEWS_Original_Broadcast_Videos":
                third_party_status = "BLOCKED_REDISTRIBUTION_PROHIBITED"
                video_perm_status = "BLOCKED_REDISTRIBUTION_PROHIBITED"
                failure_reasons.append("THIRD_PARTY_REDISTRIBUTION_PROHIBITED")
            else:
                third_party_status = "BLOCKED_UNRESOLVED_THIRD_PARTY_RIGHTS"
                video_perm_status = "BLOCKED_UNCLEARED_SOURCE_VIDEO"
                failure_reasons.append("UNRESOLVED_THIRD_PARTY_RIGHTS")
            if str(row.get("youtube_oembed_status", "")).strip() == "200" or "oembed" in str(
                row.get("video_availability_for_human_review", "")
            ).lower():
                failure_reasons.append("YOUTUBE_OEMBED_HTTP200_NOT_VIDEO_PERMISSION")
        elif "youtube" in entry.third_party_rights_conditions.lower() or "ish news" in entry.third_party_rights_conditions.lower():
            if uses_raw_video and not third_party_cleared_flag:
                third_party_status = "BLOCKED_VIDEO_RIGHTS_UNVERIFIED"
                video_perm_status = "BLOCKED_UNCLEARED_SOURCE_VIDEO"
                failure_reasons.append("UNRESOLVED_THIRD_PARTY_VIDEO_RIGHTS")
                if str(row.get("youtube_oembed_status", "")).strip() == "200":
                    failure_reasons.append("YOUTUBE_OEMBED_HTTP200_NOT_VIDEO_PERMISSION")
            elif third_party_cleared_flag:
                third_party_status = "CLEARED_WITH_WRITTEN_PROOF"
                video_perm_status = "CLEARED_OR_NOT_REQUIRED"
            else:
                third_party_status = "POSE_OR_CSV_ONLY_THIRD_PARTY_VIDEO_NOT_CLEARED"
                video_perm_status = "NOT_USED_POSE_OR_ANNOTATION_ONLY"
                restrictions.append("UNDERLYING_VIDEO_NOT_CLEARED")
        else:
            third_party_status = "CLEARED_OR_NOT_APPLICABLE"
            video_perm_status = "CLEARED_OR_NOT_REQUIRED"

        # Determine Annotation-use eligibility strictly from annotation/consent/rights clearance
        ann_blocked = bool(ann_reasons) or (
            entry.has_unresolved_third_party_rights and not third_party_cleared_flag
        )
        if ann_blocked:
            ann_elig = "BLOCKED"
        elif ann_restr:
            ann_elig = "ELIGIBLE_WITH_RESTRICTIONS"
        else:
            ann_elig = "ELIGIBLE"

        # --- Dimension C: Pose / Feature Representation Provenance & Permission ---
        derived_prov_arg = row.get("derived_feature_provenance")
        derived_prov_valid = True
        if isinstance(derived_prov_arg, Mapping) and len(derived_prov_arg) > 0:
            required_prov_keys = {"origin_entry_id", "inherited_license", "origin_provenance_ref"}
            if not required_prov_keys.issubset(set(derived_prov_arg.keys())) or any(
                not str(derived_prov_arg.get(k, "")).strip() for k in required_prov_keys
            ):
                derived_prov_valid = False
                failure_reasons.append("DERIVED_FEATURE_MISSING_SOURCE_PROVENANCE")
        elif self._is_truthy(row.get("require_derived_provenance")):
            derived_prov_valid = False
            failure_reasons.append("DERIVED_FEATURE_MISSING_SOURCE_PROVENANCE")

        feature_source_raw = str(
            row.get("feature_source")
            or row.get("feature_entry_id")
            or row.get("pose_source")
            or ""
        ).strip()
        # Annotation/text/script-only sources MUST explicitly identify a cleared feature source
        annotation_only_entries = {
            "ISL-FS-Dense",
            "ISLTranslate_CISLR_GitHub",
            "ISH_NEWS_Article",
            "ISH_NEWS_Derived_Annotations",
            "ISH_NEWS_Splits_and_Timestamps",
            "ISH_NEWS_Preprocessing_Scripts",
        }

        feature_entry: Optional[RegisterEntry] = None
        feature_reasons: List[str] = []
        feature_restr: List[str] = []
        if feature_source_raw:
            f_eid = self.resolve_entry_id(feature_source_raw, row=row)
            if f_eid is None:
                feature_reasons.append(f"UNKNOWN_FEATURE_SOURCE:{feature_source_raw}")
            else:
                feature_entry = self.get_entry(f_eid)
        elif entry.entry_id in annotation_only_entries:
            feature_reasons.append("MISSING_OR_UNVERIFIED_FEATURE_PROVENANCE")
        else:
            feature_entry = entry

        if feature_entry is not None:
            _, _, _, f_acc_reasons, f_acc_restr = self._evaluate_entry_access_and_consent(feature_entry, row)
            for fr in f_acc_reasons:
                tag = fr if feature_entry.entry_id == entry.entry_id else f"FEATURE_{fr}"
                feature_reasons.append(tag)
            if feature_entry.has_unresolved_third_party_rights and not third_party_cleared_flag:
                feature_reasons.append("FEATURE_UNRESOLVED_THIRD_PARTY_RIGHTS")
            if feature_entry.non_commercial_only and feature_entry.entry_id != entry.entry_id:
                feature_restr.append("NON_COMMERCIAL_FEATURE_SOURCE")
            feature_restr.extend(f_acc_restr)

            # Segment-to-pose temporal alignment verification required when pairing ISL-FS-Dense with GloSL poses
            if entry.entry_id == "ISL-FS-Dense" and not uses_raw_video:
                if not self._is_truthy(row.get("feature_alignment_verified")):
                    feature_reasons.append("UNALIGNED_SEGMENT_TO_POSE_TIMESTAMPS")

        # Deduplicate while preserving order
        for fr in feature_reasons:
            if fr not in failure_reasons:
                failure_reasons.append(fr)
        for rst in feature_restr:
            if rst not in restrictions:
                restrictions.append(rst)

        if not derived_prov_valid or feature_reasons:
            feature_elig = "BLOCKED"
        elif feature_restr or "UNDERLYING_VIDEO_NOT_CLEARED" in restrictions:
            feature_elig = "ELIGIBLE_WITH_RESTRICTIONS"
        else:
            feature_elig = "ELIGIBLE"

        combined_non_commercial = entry.non_commercial_only or (
            feature_entry.non_commercial_only if feature_entry is not None else True
        )
        combined_sa_review = (
            entry.share_alike_required
            or "public-nc-sa" in entry.exact_license_and_version.lower()
            or (
                feature_entry is not None
                and (
                    feature_entry.share_alike_required
                    or "public-nc-sa" in feature_entry.exact_license_and_version.lower()
                )
            )
        )
        if combined_non_commercial and "NON_COMMERCIAL_ONLY" not in restrictions:
            restrictions.append("NON_COMMERCIAL_ONLY")
        if combined_sa_review and "SHARE_ALIKE_REVIEW_REQUIRED" not in restrictions:
            restrictions.append("SHARE_ALIKE_REVIEW_REQUIRED")

        # --- Dimension D: Methodological Suitability (independent of license clearance) ---
        task_map = ENTRY_TASK_SUITABILITY.get(entry.entry_id, {})
        base_suit = task_map.get(target_task, "UNSUITABLE_UNMAPPED_TASK")
        method_status = base_suit

        if base_suit.startswith("UNSUITABLE"):
            failure_reasons.append(f"METHODOLOGICAL_UNSUITABLE:{base_suit}")
        elif base_suit == "SUITABLE_WITH_SINGLE_SIGNER_CAVEAT":
            warnings.append("SINGLE_SIGNER_CORPUS_CANNOT_CLAIM_UNSEEN_SIGNER_GENERALIZATION")
            if str(row.get("evaluation_claim", "")).strip().lower() == "unseen_signer":
                method_status = "UNSUITABLE_SINGLE_SIGNER_CANNOT_EVALUATE_UNSEEN_SIGNER"
                failure_reasons.append("SINGLE_SIGNER_UNSUITABLE_FOR_UNSEEN_SIGNER_CLAIM")
        elif base_suit == "SUITABLE_IF_EXTRACTED" and str(row.get("annotation_granularity", "")).lower() == "word_jpg":
            method_status = "UNSUITABLE_UNALIGNED_WORD_JPG"
            failure_reasons.append("UNALIGNED_WORD_LEVEL_FRAMES_UNSUITABLE_FOR_CTC")

        if target_task == "stage_a_ctc" and not base_suit.startswith("UNSUITABLE"):
            gloss_val = str(
                row.get("canonical_ordered_isl_gloss")
                or row.get("isl_gloss_canonical")
                or row.get("isl_gloss")
                or ""
            ).strip()
            if not gloss_val or gloss_val.lower() == "nan":
                method_status = "UNSUITABLE_MISSING_ORDERED_ISL_GLOSS"
                failure_reasons.append("MISSING_ORDERED_ISL_GLOSS")

            if "is_ctc_valid" in row and not self._is_truthy(row.get("is_ctc_valid")):
                method_status = "UNSUITABLE_CTC_LENGTH_OR_ALIGNMENT_INVALID"
                failure_reasons.append("CTC_LENGTH_CONSTRAINT_FAILED")

            if str(row.get("processing_status", "")).strip().lower() in {"unmapped", "excluded", "failed"}:
                method_status = "UNSUITABLE_UNMAPPED_OR_EXCLUDED_SAMPLE"
                failure_reasons.append("SAMPLE_UNMAPPED_OR_EXCLUDED")

        # --- Dimension E: Split Integrity & Cross-Dataset Partition Conflict ---
        split_integrity_status = "PASSED"
        fs_signer_sp = str(row.get("isl_fs_signer_split", "")).strip()
        isign_sp = str(row.get("isign_split", "")).strip()
        other_sp = str(row.get("other_dataset_split", "")).strip()
        row_sp = str(row.get("split", "")).strip()

        has_conflict = self._is_truthy(row.get("cross_dataset_split_conflict_flag"))
        if fs_signer_sp and isign_sp and fs_signer_sp != isign_sp:
            has_conflict = True
        if row_sp and other_sp and row_sp != other_sp:
            has_conflict = True

        if has_conflict:
            split_integrity_status = "QUARANTINED_CROSS_DATASET_SPLIT_CONFLICT"
            failure_reasons.append("CROSS_DATASET_SPLIT_CONFLICT")

        # --- Manual Override Guardrail (Rule 10) ---
        manual_override_rejected = False
        if manual_override_requested:
            non_overridable = [
                r
                for r in failure_reasons
                if any(
                    tok in r
                    for tok in (
                        "LICENSE_",
                        "WRITTEN_APPROVAL",
                        "THIRD_PARTY",
                        "OEMBED",
                        "PARTICIPANT_CONSENT",
                        "INSTITUTIONAL_ETHICS",
                        "MISSING_DATASET_SOURCE",
                        "MISSING_PROVENANCE_REF",
                        "UNKNOWN_DATASET_SOURCE",
                        "UNKNOWN_FEATURE_SOURCE",
                        "FEATURE_PROVENANCE",
                        "FEATURE_WRITTEN_APPROVAL",
                        "FEATURE_PARTICIPANT_CONSENT",
                        "FEATURE_UNRESOLVED_THIRD_PARTY",
                        "CROSS_DATASET_SPLIT_CONFLICT",
                        "CROSS_SPLIT_SOURCE_VIDEO_LEAK",
                        "UNALIGNED_SEGMENT_TO_POSE",
                    )
                )
            ]
            if non_overridable:
                manual_override_rejected = True
                if any("CROSS_DATASET_SPLIT_CONFLICT" in r or "CROSS_SPLIT_SOURCE_VIDEO_LEAK" in r for r in non_overridable):
                    failure_reasons.append("MANUAL_OVERRIDE_CANNOT_OVERRIDE_SPLIT_CONFLICT")
                if any(
                    not ("CROSS_DATASET_SPLIT_CONFLICT" in r or "CROSS_SPLIT_SOURCE_VIDEO_LEAK" in r)
                    for r in non_overridable
                ):
                    failure_reasons.append("MANUAL_OVERRIDE_CANNOT_OVERRIDE_LEGAL_RESTRICTIONS")
            elif manual_override_reason:
                warnings.append(f"MANUAL_METHODOLOGICAL_NOTE:{manual_override_reason}")

        # --- Dimension F: Final Release Eligibility Verdict ---
        if split_integrity_status.startswith("QUARANTINED"):
            decision = "QUARANTINED"
        elif failure_reasons:
            decision = "BLOCKED"
        elif restrictions:
            decision = "ELIGIBLE_WITH_RESTRICTIONS"
        else:
            decision = "ELIGIBLE"

        prov = {
            "entry_id": entry.entry_id,
            "feature_entry_id": feature_entry.entry_id if feature_entry is not None else None,
            "dataset_family": entry.dataset_family,
            "dataset_title": entry.dataset_title,
            "dataset_creators": entry.dataset_creators,
            "source_url": entry.source_url,
            "doi_or_record_id": entry.doi_or_record_id,
            "exact_license_and_version": entry.exact_license_and_version,
            "feature_license_and_version": feature_entry.exact_license_and_version if feature_entry is not None else None,
            "official_license_url": entry.official_license_url,
            "required_citation": entry.required_citation,
            "modification_disclosure_requirements": entry.modification_disclosure_requirements,
            "provenance_ref": provenance_ref,
            "canonical_source_video_key": canon_key,
            "non_commercial_only": combined_non_commercial,
            "commercial_use_allowed": not combined_non_commercial,
            "requires_share_alike_review": combined_sa_review,
            "restriction_tags": list(restrictions),
            "last_verified_date": entry.last_verified_date,
        }

        return SampleGovernanceDecision(
            sample_id=sample_id or "<missing_sample_id>",
            dataset_source_raw=raw_source,
            resolved_entry_id=entry.entry_id,
            provenance_ref=provenance_ref,
            canonical_source_video_key=canon_key,
            target_task=target_task,
            license_permission_status=license_perm,
            written_access_approval_status=written_status,
            third_party_rights_status=third_party_status,
            participant_consent_status=consent_status,
            methodological_suitability_status=method_status,
            training_eligibility_decision=decision,
            annotation_use_eligibility=ann_elig,
            underlying_video_permission_status=video_perm_status,
            feature_source_entry_id=feature_entry.entry_id if feature_entry is not None else None,
            feature_use_eligibility=feature_elig,
            split_integrity_status=split_integrity_status,
            commercial_use_allowed=not combined_non_commercial,
            non_commercial_only=combined_non_commercial,
            requires_share_alike_review=combined_sa_review,
            manual_override_requested=manual_override_requested,
            manual_override_rejected=manual_override_rejected,
            failure_reasons=failure_reasons,
            methodological_warnings=warnings,
            restriction_tags=restrictions,
            provenance_metadata=prov,
        )

    def validate_manifest_for_release(
        self,
        records: Sequence[Mapping[str, Any]],
        target_task: str = "stage_a_ctc",
        *,
        checkpoint_id: str = "candidate_manifest_audit",
        strict: bool = False,
        allow_cross_dataset_duplicate_videos: bool = False,
        manual_override_requested: bool = False,
        manual_override_reason: str = "",
    ) -> Tuple[List[Dict[str, Any]], ManifestGovernanceReport]:
        """Validate all candidate rows for a target task, enforce deduplication and release gate."""
        decisions: List[SampleGovernanceDecision] = [
            self.evaluate_sample(
                row,
                target_task=target_task,
                manual_override_requested=manual_override_requested,
                manual_override_reason=manual_override_reason,
            )
            for row in records
        ]

        # Track underlying source-video keys across datasets and splits (Requirement 8)
        key_to_sources: Dict[str, set] = defaultdict(set)
        key_to_splits: Dict[str, set] = defaultdict(set)
        for row, dec in zip(records, decisions):
            k = dec.canonical_source_video_key
            if not k:
                continue
            key_to_sources[k].add(dec.resolved_entry_id or dec.dataset_source_raw)
            sp = str(row.get("split") or row.get("isign_split") or row.get("isl_fs_signer_split") or "").strip()
            if sp:
                key_to_splits[k].add(sp)

        cross_ds_dups = {k: sorted(v) for k, v in key_to_sources.items() if len(v) > 1}
        cross_split_leaks = {k: sorted(v) for k, v in key_to_splits.items() if len(v) > 1}

        # Apply duplicate / cross-split governance rules back onto decisions
        seen_eligible_keys: Dict[str, str] = {}
        eligible_rows: List[Dict[str, Any]] = []
        eligible_decisions: List[SampleGovernanceDecision] = []
        blocked_rows: List[Dict[str, Any]] = []
        quarantined_ids: List[str] = []
        reason_counts: Dict[str, int] = defaultdict(int)

        for row, dec in zip(records, decisions):
            k = dec.canonical_source_video_key
            if k in cross_split_leaks:
                dec.split_integrity_status = "BLOCKED_CROSS_SPLIT_LEAK"
                dec.failure_reasons.append(f"CROSS_SPLIT_SOURCE_VIDEO_LEAK:{','.join(cross_split_leaks[k])}")
                dec.training_eligibility_decision = "QUARANTINED"
            elif k and k in cross_ds_dups and not allow_cross_dataset_duplicate_videos:
                if dec.is_eligible and k in seen_eligible_keys:
                    dec.failure_reasons.append(
                        f"CROSS_DATASET_DUPLICATE_SOURCE_VIDEO:{seen_eligible_keys[k]}"
                    )
                    dec.training_eligibility_decision = "BLOCKED"
                elif dec.is_eligible:
                    dec.methodological_warnings.append(
                        f"PRIMARY_REPRESENTATIVE_OF_CROSS_DATASET_VIDEO:{','.join(cross_ds_dups[k])}"
                    )

            for rsn in dec.failure_reasons:
                reason_counts[rsn] += 1

            if dec.training_eligibility_decision == "QUARANTINED":
                quarantined_ids.append(dec.sample_id)

            if dec.is_eligible:
                if k:
                    seen_eligible_keys[k] = dec.sample_id
                enriched = dict(row)
                enriched["governance_entry_id"] = dec.resolved_entry_id
                enriched["feature_entry_id"] = dec.feature_source_entry_id
                enriched["governance_license"] = dec.provenance_metadata.get("exact_license_and_version", "")
                enriched["non_commercial_only"] = dec.non_commercial_only
                enriched["canonical_source_video_key"] = dec.canonical_source_video_key
                enriched["governance_eligibility"] = dec.training_eligibility_decision
                eligible_rows.append(enriched)
                eligible_decisions.append(dec)
            else:
                blocked_rows.append({
                    "sample_id": dec.sample_id,
                    "dataset_source": dec.dataset_source_raw,
                    "resolved_entry_id": dec.resolved_entry_id,
                    "feature_source_entry_id": dec.feature_source_entry_id,
                    "canonical_source_video_key": dec.canonical_source_video_key,
                    "training_eligibility_decision": dec.training_eligibility_decision,
                    "split_integrity_status": dec.split_integrity_status,
                    "failure_reasons": list(dec.failure_reasons),
                    "decision": dec.to_dict(),
                })

        ckpt_prov = build_checkpoint_provenance_record(
            checkpoint_id=checkpoint_id,
            target_task=target_task,
            eligible_decisions=eligible_decisions,
            registry=self,
        )

        report = ManifestGovernanceReport(
            target_task=target_task,
            register_path=str(self.register_path),
            register_sha256=self.register_sha256,
            total_samples=len(records),
            eligible_count=len(eligible_decisions),
            eligible_with_restrictions_count=sum(
                1 for d in eligible_decisions if d.training_eligibility_decision == "ELIGIBLE_WITH_RESTRICTIONS"
            ),
            blocked_count=len(blocked_rows),
            cross_dataset_duplicate_video_keys=cross_ds_dups,
            cross_split_source_video_leaks=cross_split_leaks,
            failure_reason_counts=dict(sorted(reason_counts.items())),
            non_commercial_sample_count=sum(1 for d in eligible_decisions if d.non_commercial_only),
            eligible_sample_ids=[d.sample_id for d in eligible_decisions],
            blocked_samples=blocked_rows,
            sample_decisions=[d.to_dict() for d in decisions],
            checkpoint_provenance=ckpt_prov,
            quarantined_count=len(quarantined_ids),
            quarantined_sample_ids=quarantined_ids,
        )

        if strict and (blocked_rows or cross_split_leaks):
            raise GovernanceViolationError(
                f"Governance release gate failed for task '{target_task}': "
                f"{len(blocked_rows)} blocked samples, {len(cross_split_leaks)} cross-split source-video leaks. "
                f"Reasons: {dict(reason_counts)}"
            )

        return eligible_rows, report


def get_authoritative_registry(
    register_path: Optional[Union[str, Path]] = None,
) -> GovernanceRegistry:
    """Convenience constructor loading the authoritative P12.12.1 register."""
    return GovernanceRegistry(register_path=register_path)
