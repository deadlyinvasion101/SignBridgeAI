"""SignBridge AI — Offline Native-Signer Pilot Data-Intake Validator (P12.14).

Validates candidate pilot recordings, annotations, independent consent permissions,
provenance, governance clearance, and Protocol A (unseen-signer) / Protocol B
(unseen-sentence) split integrity BEFORE samples may enter a research manifest.

Reuses:
  - GovernanceRegistry & build_derived_feature_provenance (P12.12.1 / P12.13.1)
  - inspect_video_file (src/data/verify_dataset.py)
  - Stage A gloss canonicalization conventions (src/conversational/p12_8_vocab.py)
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

from SignBridgeAI.src.data.verify_dataset import inspect_video_file
from .governance import (
    GovernanceRegistry,
    GovernanceViolationError,
    build_checkpoint_provenance_record,
    build_derived_feature_provenance,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SUPPORTED_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi"}
VALID_SPLITS = {"train", "val", "test"}
VALID_PROTOCOLS = {"protocol_a_unseen_signer", "protocol_b_unseen_sentence", "both"}

REQUIRED_PILOT_MANIFEST_COLUMNS = [
    "sample_id",
    "dataset_source",
    "provenance_ref",
    "signer_id",
    "native_signer_status",
    "prompt_id",
    "sentence_id",
    "utterance_group_id",
    "camera_view",
    "take_id",
    "video_path",
    "sha256",
    "width",
    "height",
    "fps",
    "frame_count",
    "duration_sec",
    "raw_ordered_isl_gloss",
    "canonical_ordered_isl_gloss",
    "english_translation",
    "annotator_id",
    "reviewer_id",
    "annotation_confidence",
    "annotation_status",
    "gloss_timestamps_json",
    "recording_consent_status",
    "research_use_permission",
    "model_training_permission",
    "public_distribution_permission",
    "institutional_ethics_approved",
    "face_free_verified",
    "split",
]

PSEUDONYM_SIGNER_RE = re.compile(r"^(?:ns_pilot|signer)_[a-z0-9_]{2,24}$")
FORBIDDEN_PII_SIGNER_RE = re.compile(r"(@|\s|\+?\d{7,}|gmail|yahoo|outlook|phone|email|fullname)", re.I)


def is_valid_pseudonymous_signer_id(signer_id: str) -> bool:
    """Return True only if signer_id follows strict pseudonym convention without PII."""
    s = str(signer_id or "").strip()
    if not s or FORBIDDEN_PII_SIGNER_RE.search(s):
        return False
    return bool(PSEUDONYM_SIGNER_RE.match(s))


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA256 checksum of a file via streaming reads."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class PilotSampleValidationResult:
    """Independent per-sample validation and permission breakdown."""

    sample_id: str
    signer_id: str
    prompt_id: str
    sentence_id: str
    utterance_group_id: str
    camera_view: str
    take_id: str
    split: str
    actual_sha256: str
    video_readable: bool

    # Four strictly separated consent / permission statuses
    recording_consent_status: str          # "GRANTED" | "BLOCKED"
    research_use_permission_status: str    # "GRANTED" | "BLOCKED"
    model_training_permission_status: str  # "GRANTED" | "BLOCKED"
    public_distribution_status: str        # "PUBLIC_ALLOWED" | "INTERNAL_ONLY" | "BLOCKED"

    # Technical, annotation, governance, split, and final release status
    metadata_and_media_status: str         # "PASSED" | "FAILED"
    annotation_qa_status: str              # "VERIFIED" | "INTENTIONALLY_EMPTY" | "QUARANTINED_UNCERTAIN" | "FAILED"
    governance_eligibility: str            # "ELIGIBLE" | "ELIGIBLE_WITH_RESTRICTIONS" | "QUARANTINED" | "BLOCKED"
    split_integrity_status: str            # "PASSED" | "QUARANTINED"
    final_intake_status: str               # "ELIGIBLE_INTERNAL" | "ELIGIBLE_PUBLIC" | "QUARANTINED"
    training_eligible: bool
    quarantine_reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    derived_feature_provenance: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PilotSplitAssessment:
    """Split adequacy and leakage summary for Protocol A or Protocol B."""

    protocol: str
    checked: bool
    leakage_free: bool
    cohort_or_corpus_adequate: bool
    adequacy_note: str
    distinct_signers: int
    distinct_sentences: int
    split_sample_counts: Dict[str, int]
    split_signer_counts: Dict[str, int]
    split_sentence_counts: Dict[str, int]
    cross_split_signer_leaks: Dict[str, List[str]]
    cross_split_sentence_leaks: Dict[str, List[str]]
    cross_view_or_take_leaks: Dict[str, List[str]]


@dataclass
class PilotIntakeValidationReport:
    """Machine-readable offline validation report for native-signer pilot intake."""

    manifest_path: str
    authoritative_register_sha256: str
    protocol_mode: str
    total_samples: int
    eligible_training_count: int
    eligible_internal_only_count: int
    eligible_public_count: int
    quarantined_count: int
    quarantine_reason_counts: Dict[str, int]
    duplicate_sha256_groups: Dict[str, List[str]]
    split_assessments: Dict[str, Dict[str, Any]]
    checkpoint_provenance: Dict[str, Any]
    sample_results: List[Dict[str, Any]]
    quarantined_samples: List[Dict[str, Any]]
    eligible_sample_ids: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def render_human_readable_summary(report: PilotIntakeValidationReport) -> str:
    """Render concise human-readable Markdown intake validation report."""
    lines = [
        "# SignBridge AI — Native Pilot Data-Intake Validation Summary",
        "",
        f"- **Manifest:** `{report.manifest_path}`",
        f"- **Authoritative Register SHA256:** `{report.authoritative_register_sha256}`",
        f"- **Protocol Mode:** `{report.protocol_mode}`",
        f"- **Total Samples Audited:** `{report.total_samples}`",
        f"- **Training-Eligible Samples:** `{report.eligible_training_count}` "
        f"(Internal-Only: `{report.eligible_internal_only_count}`, Public-Permitted: `{report.eligible_public_count}`)",
        f"- **Quarantined Samples:** `{report.quarantined_count}`",
        "",
        "## Split Assessments",
    ]
    for proto, info in report.split_assessments.items():
        lines.append(
            f"- **{proto}:** leakage_free=`{info['leakage_free']}`, "
            f"adequate=`{info['cohort_or_corpus_adequate']}` — {info['adequacy_note']} "
            f"(signers={info['distinct_signers']}, sentences={info['distinct_sentences']})"
        )
    lines.extend(["", "## Quarantine Reason Breakdown"])
    if report.quarantine_reason_counts:
        for reason, count in report.quarantine_reason_counts.items():
            lines.append(f"- `{reason}`: `{count}`")
    else:
        lines.append("- None (`0` quarantined reasons)")
    if report.quarantined_samples:
        lines.extend(["", "## Quarantined Sample Details"])
        for q in report.quarantined_samples:
            lines.append(f"- `{q['sample_id']}`: {', '.join(q['quarantine_reasons'])}")
    return "\n".join(lines)


class NativePilotIntakeValidator:
    """Offline validator for native-signer pilot intake manifests and raw video assets."""

    def __init__(
        self,
        *,
        video_root: Optional[Union[str, Path]] = None,
        governance_register_path: Optional[Union[str, Path]] = None,
        min_width: int = 640,
        min_height: int = 480,
        min_fps: float = 20.0,
        min_duration_sec: float = 0.5,
        max_duration_sec: float = 30.0,
    ):
        self.video_root = Path(video_root) if video_root is not None else PROJECT_ROOT
        self.registry = GovernanceRegistry(register_path=governance_register_path)
        self.min_width = min_width
        self.min_height = min_height
        self.min_fps = min_fps
        self.min_duration_sec = min_duration_sec
        self.max_duration_sec = max_duration_sec

    @staticmethod
    def _is_granted(val: Any) -> bool:
        s = str(val or "").strip().lower()
        return s in {"granted", "yes", "true", "1", "verified", "verified_signed_consent", "signed_informed_consent", "approved"}

    @staticmethod
    def _parse_float(val: Any) -> Optional[float]:
        try:
            s = str(val or "").strip()
            return float(s) if s else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _parse_int(val: Any) -> Optional[int]:
        try:
            s = str(val or "").strip()
            return int(float(s)) if s else None
        except (TypeError, ValueError):
            return None

    def _resolve_video_path(self, raw_path: str, manifest_dir: Optional[Path]) -> Path:
        p = Path(raw_path)
        if p.is_absolute():
            return p
        if (self.video_root / p).exists():
            return self.video_root / p
        if manifest_dir is not None and (manifest_dir / p).exists():
            return manifest_dir / p
        return self.video_root / p

    def _validate_single_row_technical_and_qa(
        self,
        row: Mapping[str, Any],
        manifest_dir: Optional[Path],
    ) -> Tuple[PilotSampleValidationResult, Dict[str, Any]]:
        reasons: List[str] = []
        warnings: List[str] = []

        sample_id = str(row.get("sample_id") or "").strip()
        signer_id = str(row.get("signer_id") or "").strip()
        prompt_id = str(row.get("prompt_id") or "").strip()
        sentence_id = str(row.get("sentence_id") or "").strip()
        utt_group = str(row.get("utterance_group_id") or "").strip()
        cam_view = str(row.get("camera_view") or "").strip()
        take_id = str(row.get("take_id") or "").strip()
        split = str(row.get("split") or "").strip().lower()

        # 1. Required fields check (allow gloss_timestamps_json empty, intentionally empty handled below)
        always_required = [
            "sample_id",
            "dataset_source",
            "provenance_ref",
            "signer_id",
            "prompt_id",
            "sentence_id",
            "utterance_group_id",
            "camera_view",
            "take_id",
            "video_path",
            "sha256",
            "split",
        ]
        for col in always_required:
            if not str(row.get(col) or "").strip():
                reasons.append(f"MISSING_REQUIRED_FIELD:{col}")

        if split and split not in VALID_SPLITS:
            reasons.append(f"INVALID_SPLIT_VALUE:{split}")

        # 6. Pseudonymous signer ID validation
        if signer_id and not is_valid_pseudonymous_signer_id(signer_id):
            reasons.append("NON_PSEUDONYMOUS_OR_INVALID_SIGNER_ID")

        # 2, 3, 4. Video file existence, format, OpenCV checks & SHA256 integrity
        raw_vpath = str(row.get("video_path") or "").strip()
        declared_sha = str(row.get("sha256") or "").strip().lower()
        actual_sha = ""
        video_readable = False
        media_failed = False

        if raw_vpath:
            vpath = self._resolve_video_path(raw_vpath, manifest_dir)
            if vpath.suffix.lower() not in SUPPORTED_VIDEO_EXTS:
                reasons.append(f"UNSUPPORTED_VIDEO_FORMAT:{vpath.suffix or 'none'}")
                media_failed = True
            vstats = inspect_video_file(vpath)
            if not vstats["exists"]:
                reasons.append("MISSING_VIDEO_FILE")
                media_failed = True
            elif vstats["is_empty"] or not vstats["is_readable"]:
                reasons.append("UNREADABLE_OR_EMPTY_VIDEO_FILE")
                media_failed = True
            else:
                video_readable = True
                actual_sha = compute_file_sha256(vpath)
                if declared_sha and actual_sha != declared_sha:
                    reasons.append("SHA256_MISMATCH")
                    media_failed = True

                # Check technical specs (actual stream when OpenCV reads >0 else manifest fields)
                w_val = vstats["width"] if vstats["width"] > 0 else (self._parse_int(row.get("width")) or 0)
                h_val = vstats["height"] if vstats["height"] > 0 else (self._parse_int(row.get("height")) or 0)
                fps_val = vstats["fps"] if vstats["fps"] > 0 else (self._parse_float(row.get("fps")) or 0.0)
                dur_val = (
                    vstats["duration_sec"]
                    if vstats["duration_sec"] > 0
                    else (self._parse_float(row.get("duration_sec")) or 0.0)
                )

                if w_val < self.min_width or h_val < self.min_height:
                    reasons.append(f"INSUFFICIENT_VIDEO_RESOLUTION:{w_val}x{h_val}")
                    media_failed = True
                if fps_val < self.min_fps:
                    reasons.append(f"INSUFFICIENT_FPS:{fps_val}")
                    media_failed = True
                if dur_val < self.min_duration_sec or dur_val > self.max_duration_sec:
                    reasons.append(f"DURATION_OUT_OF_RANGE:{dur_val}")
                    media_failed = True
        else:
            media_failed = True

        media_status = "FAILED" if media_failed else "PASSED"

        # 8. Annotation and review completeness + uncertainty handling
        raw_gloss = str(row.get("raw_ordered_isl_gloss") or "").strip()
        canon_gloss = str(row.get("canonical_ordered_isl_gloss") or "").strip()
        eng_trans = str(row.get("english_translation") or "").strip()
        ann_id = str(row.get("annotator_id") or "").strip()
        rev_id = str(row.get("reviewer_id") or "").strip()
        ann_conf = str(row.get("annotation_confidence") or "").strip().lower()
        ann_status = str(row.get("annotation_status") or "").strip().lower()

        if ann_status == "uncertain" or "[UNCERTAIN" in raw_gloss.upper() or "[UNCERTAIN" in canon_gloss.upper() or ann_conf in {"low", "uncertain", "unresolved"}:
            qa_status = "QUARANTINED_UNCERTAIN"
            reasons.append("UNCERTAIN_ANNOTATION_REQUIRES_REVIEW")
        elif ann_status == "verified_empty" and raw_gloss in {"", "[EMPTY]"}:
            qa_status = "INTENTIONALLY_EMPTY"
            reasons.append("INTENTIONALLY_EMPTY_CLIP_EXCLUDED_FROM_NONBLANK_CTC")
        else:
            qa_missing = False
            if not raw_gloss or not canon_gloss:
                reasons.append("MISSING_GLOSS_ANNOTATION")
                qa_missing = True
            if not eng_trans:
                reasons.append("MISSING_ENGLISH_TRANSLATION")
                qa_missing = True
            if not ann_id:
                reasons.append("MISSING_ANNOTATOR_ID")
                qa_missing = True
            if not rev_id:
                reasons.append("MISSING_REVIEWER_ID")
                qa_missing = True
            if ann_status not in {"verified", "verified_dual_review"}:
                reasons.append(f"ANNOTATION_NOT_VERIFIED:{ann_status or 'missing'}")
                qa_missing = True
            # Guard against naive copy of English text directly as canonical gloss
            if eng_trans and canon_gloss and eng_trans.strip().upper() == canon_gloss.strip().upper() and len(canon_gloss.split()) >= 4:
                warnings.append("GLOSS_MATCHES_FULL_ENGLISH_WORD_FOR_WORD_CHECK_NATURAL_ISL")
            qa_status = "FAILED" if qa_missing else "VERIFIED"

        # Optional gloss timestamp validation if supplied
        ts_raw = str(row.get("gloss_timestamps_json") or "").strip()
        if ts_raw:
            try:
                ts_list = json.loads(ts_raw)
                if not isinstance(ts_list, list):
                    reasons.append("INVALID_GLOSS_TIMESTAMPS_JSON")
                else:
                    prev_end = -1
                    for seg in ts_list:
                        sf = int(seg["start_frame"])
                        ef = int(seg["end_frame"])
                        if sf < 0 or ef <= sf or sf < prev_end:
                            reasons.append("INVALID_GLOSS_TIMESTAMP_INTERVAL")
                            break
                        prev_end = ef
            except Exception:
                reasons.append("MALFORMED_GLOSS_TIMESTAMPS_JSON")

        # 9. Four independent permission checks
        ethics_ok = self._is_granted(row.get("institutional_ethics_approved"))
        face_free_ok = self._is_granted(row.get("face_free_verified"))
        rec_ok = self._is_granted(row.get("recording_consent_status"))
        res_ok = self._is_granted(row.get("research_use_permission"))
        train_ok = self._is_granted(row.get("model_training_permission"))
        pub_raw = str(row.get("public_distribution_permission") or "").strip().lower()

        rec_perm = "GRANTED" if (rec_ok and ethics_ok) else "BLOCKED"
        res_perm = "GRANTED" if res_ok else "BLOCKED"
        train_perm = "GRANTED" if train_ok else "BLOCKED"

        if not ethics_ok:
            reasons.append("INSTITUTIONAL_ETHICS_NOT_APPROVED")
        if not face_free_ok:
            reasons.append("FACE_FREE_VISUAL_SCOPE_NOT_VERIFIED")
        if not rec_ok:
            reasons.append("MISSING_RECORDING_CONSENT")
        if not res_ok:
            reasons.append("MISSING_RESEARCH_USE_PERMISSION")
        if not train_ok:
            reasons.append("MISSING_MODEL_TRAINING_PERMISSION")

        if pub_raw in {"granted", "public_pose_only", "public_allowed"}:
            pub_perm = "PUBLIC_ALLOWED"
        elif pub_raw in {"restricted_internal_only", "denied", "no", "false", "internal_only"}:
            pub_perm = "INTERNAL_ONLY"
        else:
            pub_perm = "BLOCKED"
            reasons.append("MISSING_PUBLIC_DISTRIBUTION_STATUS")

        # 10 & 13. Authoritative GovernanceRegistry verification (P12.12.1 register)
        gov_row = dict(row)
        prov_ref_val = str(row.get("provenance_ref") or "").strip()
        if prov_ref_val:
            gov_row.setdefault("original_video_ref", prov_ref_val)
        gov_row["canonical_ordered_isl_gloss"] = canon_gloss
        gov_row["participant_consent_verified"] = rec_ok
        gov_row["institutional_ethics_approved"] = ethics_ok
        gov_row["face_free_verified"] = face_free_ok

        gov_dec = self.registry.evaluate_sample(gov_row, target_task="stage_a_ctc")
        for fr in gov_dec.failure_reasons:
            if fr not in reasons:
                reasons.append(f"GOVERNANCE:{fr}")

        derived_prov: Dict[str, Any] = {}
        if gov_dec.resolved_entry_id is not None:
            derived_prov = build_derived_feature_provenance(
                sample_id=sample_id or "<missing>",
                decision=gov_dec,
                register_entry=self.registry.get_entry(gov_dec.resolved_entry_id),
                feature_path=raw_vpath,
                face_free_verified=face_free_ok,
            )
            derived_prov["permission_breakdown"] = {
                "recording_consent": rec_perm,
                "research_use": res_perm,
                "model_training": train_perm,
                "public_distribution": pub_perm,
            }

        res = PilotSampleValidationResult(
            sample_id=sample_id or "<missing>",
            signer_id=signer_id or "<missing>",
            prompt_id=prompt_id or "<missing>",
            sentence_id=sentence_id or "<missing>",
            utterance_group_id=utt_group or "<missing>",
            camera_view=cam_view or "<missing>",
            take_id=take_id or "<missing>",
            split=split or "<missing>",
            actual_sha256=actual_sha,
            video_readable=video_readable,
            recording_consent_status=rec_perm,
            research_use_permission_status=res_perm,
            model_training_permission_status=train_perm,
            public_distribution_status=pub_perm,
            metadata_and_media_status=media_status,
            annotation_qa_status=qa_status,
            governance_eligibility=gov_dec.training_eligibility_decision,
            split_integrity_status="PASSED",
            final_intake_status="PENDING",
            training_eligible=False,
            quarantine_reasons=reasons,
            warnings=warnings + gov_dec.methodological_warnings,
            derived_feature_provenance=derived_prov,
        )
        return res, gov_row

    def validate_records(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        manifest_path_label: str = "<in_memory_manifest>",
        manifest_dir: Optional[Path] = None,
        protocol_mode: str = "protocol_a_unseen_signer",
        strict: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], PilotIntakeValidationReport]:
        """Run complete offline intake validation across all candidate pilot rows."""
        if protocol_mode not in VALID_PROTOCOLS:
            raise ValueError(f"Unsupported protocol_mode '{protocol_mode}'. Valid: {sorted(VALID_PROTOCOLS)}")

        results: List[PilotSampleValidationResult] = []
        gov_rows: List[Dict[str, Any]] = []
        for row in records:
            res, grow = self._validate_single_row_technical_and_qa(row, manifest_dir=manifest_dir)
            results.append(res)
            gov_rows.append(grow)

        # 5. Duplicate video SHA256 detection & sample_id duplicate check
        hash_to_ids: Dict[str, List[str]] = defaultdict(list)
        seen_ids: Set[str] = set()
        for res in results:
            if res.sample_id in seen_ids and res.sample_id != "<missing>":
                res.quarantine_reasons.append("DUPLICATE_SAMPLE_ID")
            seen_ids.add(res.sample_id)
            if res.actual_sha256:
                hash_to_ids[res.actual_sha256].append(res.sample_id)

        duplicate_sha_groups = {h: ids for h, ids in hash_to_ids.items() if len(ids) > 1}
        for h, ids in duplicate_sha_groups.items():
            for res in results:
                if res.actual_sha256 == h:
                    res.quarantine_reasons.append(f"DUPLICATE_VIDEO_SHA256:{','.join(ids)}")

        # 11 & 12. Split consistency + cross-view / cross-take leakage checks
        signer_splits: Dict[str, Set[str]] = defaultdict(set)
        sentence_splits: Dict[str, Set[str]] = defaultdict(set)
        utt_group_splits: Dict[str, Set[str]] = defaultdict(set)
        signer_sentence_splits: Dict[str, Set[str]] = defaultdict(set)

        split_counts: Dict[str, int] = defaultdict(int)
        split_signers: Dict[str, Set[str]] = defaultdict(set)
        split_sentences: Dict[str, Set[str]] = defaultdict(set)

        for res in results:
            sp = res.split if res.split in VALID_SPLITS else ""
            if not sp:
                continue
            split_counts[sp] += 1
            if res.signer_id != "<missing>":
                signer_splits[res.signer_id].add(sp)
                split_signers[sp].add(res.signer_id)
            if res.sentence_id != "<missing>":
                sentence_splits[res.sentence_id].add(sp)
                split_sentences[sp].add(res.sentence_id)
            if res.utterance_group_id != "<missing>":
                utt_group_splits[res.utterance_group_id].add(sp)
            if res.signer_id != "<missing>" and res.sentence_id != "<missing>":
                signer_sentence_splits[f"{res.signer_id}::{res.sentence_id}"].add(sp)

        signer_leaks = {k: sorted(v) for k, v in signer_splits.items() if len(v) > 1}
        sentence_leaks = {k: sorted(v) for k, v in sentence_splits.items() if len(v) > 1}
        view_or_take_leaks: Dict[str, List[str]] = {}
        for k, v in utt_group_splits.items():
            if len(v) > 1:
                view_or_take_leaks[f"utterance_group:{k}"] = sorted(v)
        for k, v in signer_sentence_splits.items():
            if len(v) > 1:
                view_or_take_leaks[f"repeated_take:{k}"] = sorted(v)

        check_a = protocol_mode in {"protocol_a_unseen_signer", "both"}
        check_b = protocol_mode in {"protocol_b_unseen_sentence", "both"}

        for res in results:
            if check_a and res.signer_id in signer_leaks:
                res.split_integrity_status = "QUARANTINED"
                res.quarantine_reasons.append(f"CROSS_SPLIT_SIGNER_LEAKAGE:{','.join(signer_leaks[res.signer_id])}")
            if check_b and res.sentence_id in sentence_leaks:
                res.split_integrity_status = "QUARANTINED"
                res.quarantine_reasons.append(f"CROSS_SPLIT_SENTENCE_LEAKAGE:{','.join(sentence_leaks[res.sentence_id])}")
            if f"utterance_group:{res.utterance_group_id}" in view_or_take_leaks:
                res.split_integrity_status = "QUARANTINED"
                res.quarantine_reasons.append("CROSS_VIEW_SPLIT_LEAKAGE")
            if f"repeated_take:{res.signer_id}::{res.sentence_id}" in view_or_take_leaks:
                res.split_integrity_status = "QUARANTINED"
                res.quarantine_reasons.append("CROSS_TAKE_SPLIT_LEAKAGE")

        # Final status decision per sample
        eligible_rows: List[Dict[str, Any]] = []
        quarantined_rows: List[Dict[str, Any]] = []
        eligible_ids: List[str] = []
        eligible_gov_decisions = []
        reason_counts: Dict[str, int] = defaultdict(int)

        for raw, res, grow in zip(records, results, gov_rows):
            for rsn in res.quarantine_reasons:
                reason_counts[rsn] += 1

            if res.quarantine_reasons:
                res.training_eligible = False
                res.final_intake_status = "QUARANTINED"
                quarantined_rows.append(res.to_dict())
            else:
                res.training_eligible = True
                res.final_intake_status = (
                    "ELIGIBLE_PUBLIC" if res.public_distribution_status == "PUBLIC_ALLOWED" else "ELIGIBLE_INTERNAL"
                )
                eligible_ids.append(res.sample_id)
                enriched = dict(raw)
                enriched["intake_status"] = res.final_intake_status
                enriched["actual_sha256"] = res.actual_sha256
                enriched["derived_feature_provenance_json"] = json.dumps(res.derived_feature_provenance)
                eligible_rows.append(enriched)
                eligible_gov_decisions.append(self.registry.evaluate_sample(grow, target_task="stage_a_ctc"))

        # Protocol A & B split adequacy assessments
        assessments: Dict[str, Dict[str, Any]] = {}
        distinct_signers = len(signer_splits)
        distinct_sentences = len(sentence_splits)

        if check_a:
            a_leak_free = len(signer_leaks) == 0 and len(view_or_take_leaks) == 0
            all_3_splits_populated = all(len(split_signers[s]) > 0 for s in ("train", "val", "test"))
            adequate_a = distinct_signers >= 3 and all_3_splits_populated
            note_a = (
                "Protocol A signer-disjoint requirements satisfied (verify native-deaf cohort diversity)."
                if adequate_a
                else (
                    f"Dataset too small or imbalanced for Protocol A unseen-signer evaluation "
                    f"(distinct_signers={distinct_signers}, split_signers={ {s: len(split_signers[s]) for s in ('train','val','test')} }); "
                    "treat as workflow-validation pilot only."
                )
            )
            assessments["protocol_a_unseen_signer"] = asdict(
                PilotSplitAssessment(
                    protocol="protocol_a_unseen_signer",
                    checked=True,
                    leakage_free=a_leak_free,
                    cohort_or_corpus_adequate=adequate_a,
                    adequacy_note=note_a,
                    distinct_signers=distinct_signers,
                    distinct_sentences=distinct_sentences,
                    split_sample_counts={s: split_counts[s] for s in ("train", "val", "test")},
                    split_signer_counts={s: len(split_signers[s]) for s in ("train", "val", "test")},
                    split_sentence_counts={s: len(split_sentences[s]) for s in ("train", "val", "test")},
                    cross_split_signer_leaks=signer_leaks,
                    cross_split_sentence_leaks={},
                    cross_view_or_take_leaks=view_or_take_leaks,
                )
            )

        if check_b:
            b_leak_free = len(sentence_leaks) == 0 and len(view_or_take_leaks) == 0
            all_3_sent_populated = all(len(split_sentences[s]) > 0 for s in ("train", "val", "test"))
            adequate_b = distinct_sentences >= 15 and all_3_sent_populated
            note_b = (
                "Protocol B sentence-disjoint split satisfied."
                if adequate_b
                else (
                    f"Dataset too small for statistical Protocol B evaluation "
                    f"(distinct_sentences={distinct_sentences}, split_sentences={ {s: len(split_sentences[s]) for s in ('train','val','test')} }); "
                    "treat as workflow-validation pilot only."
                )
            )
            assessments["protocol_b_unseen_sentence"] = asdict(
                PilotSplitAssessment(
                    protocol="protocol_b_unseen_sentence",
                    checked=True,
                    leakage_free=b_leak_free,
                    cohort_or_corpus_adequate=adequate_b,
                    adequacy_note=note_b,
                    distinct_signers=distinct_signers,
                    distinct_sentences=distinct_sentences,
                    split_sample_counts={s: split_counts[s] for s in ("train", "val", "test")},
                    split_signer_counts={s: len(split_signers[s]) for s in ("train", "val", "test")},
                    split_sentence_counts={s: len(split_sentences[s]) for s in ("train", "val", "test")},
                    cross_split_signer_leaks={},
                    cross_split_sentence_leaks=sentence_leaks,
                    cross_view_or_take_leaks=view_or_take_leaks,
                )
            )

        ckpt_prov = build_checkpoint_provenance_record(
            checkpoint_id="native_pilot_intake_candidate",
            target_task="stage_a_ctc",
            eligible_decisions=eligible_gov_decisions,
            registry=self.registry,
        )

        report = PilotIntakeValidationReport(
            manifest_path=manifest_path_label,
            authoritative_register_sha256=self.registry.register_sha256,
            protocol_mode=protocol_mode,
            total_samples=len(results),
            eligible_training_count=len(eligible_rows),
            eligible_internal_only_count=sum(1 for r in results if r.final_intake_status == "ELIGIBLE_INTERNAL"),
            eligible_public_count=sum(1 for r in results if r.final_intake_status == "ELIGIBLE_PUBLIC"),
            quarantined_count=len(quarantined_rows),
            quarantine_reason_counts=dict(sorted(reason_counts.items())),
            duplicate_sha256_groups=duplicate_sha_groups,
            split_assessments=assessments,
            checkpoint_provenance=ckpt_prov,
            sample_results=[r.to_dict() for r in results],
            quarantined_samples=quarantined_rows,
            eligible_sample_ids=eligible_ids,
        )

        if strict and (quarantined_rows or signer_leaks or sentence_leaks or view_or_take_leaks):
            raise GovernanceViolationError(
                f"Pilot intake validation failed under strict mode: {len(quarantined_rows)} quarantined. "
                f"Reasons: {dict(reason_counts)}"
            )

        return eligible_rows, quarantined_rows, report

    def validate_manifest_file(
        self,
        manifest_path: Union[str, Path],
        *,
        protocol_mode: str = "protocol_a_unseen_signer",
        strict: bool = False,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], PilotIntakeValidationReport]:
        """Load a CSV intake manifest and run complete validation."""
        mpath = Path(manifest_path)
        if not mpath.exists():
            raise FileNotFoundError(f"Pilot intake manifest not found: {mpath}")
        with mpath.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
        return self.validate_records(
            rows,
            manifest_path_label=str(mpath),
            manifest_dir=mpath.parent,
            protocol_mode=protocol_mode,
            strict=strict,
        )
