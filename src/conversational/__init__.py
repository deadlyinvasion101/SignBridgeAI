"""SignBridge AI — Conversational ISL Translation Module.

Two-stage conversational pilot architecture:
- Stage A: 300-D Face-Free Visual Pose Sequence -> ISL Gloss Sequence (CTC)
- Stage B: ISL Gloss Sequence -> English Sentence (Seq2Seq Translation)
"""

from .dataset import (
    ConversationalVocab,
    ConversationalPilotDataset,
    collate_conversational_pilot,
)
from .models import (
    PositionalEncoding,
    VisualToGlossCTCModel,
    compute_conv1d_output_lengths,
    MaskedBiGRUCTCModel,
    Attention,
    GlossToEnglishSeq2Seq,
    TwoStageConversationalPipeline,
)
from .p12_8_vocab import (
    GLOSS_CANONICALIZATION_AUDIT,
    SEQUENCE_ANNOTATION_OVERRIDES,
    StageACleanGlossVocab,
    canonicalize_gloss,
    strip_raw_gloss_tokens,
)
from .governance import (
    AUTHORITATIVE_REGISTER_REL,
    GovernanceRegistry,
    GovernanceViolationError,
    ManifestGovernanceReport,
    RegisterEntry,
    SampleGovernanceDecision,
    SupersededRegisterError,
    build_checkpoint_provenance_record,
    build_derived_feature_provenance,
    canonicalize_source_video_key,
    get_authoritative_registry,
)
from .pilot_intake import (
    REQUIRED_PILOT_MANIFEST_COLUMNS,
    NativePilotIntakeValidator,
    PilotIntakeValidationReport,
    PilotSampleValidationResult,
    PilotSplitAssessment,
    compute_file_sha256,
    is_valid_pseudonymous_signer_id,
    render_human_readable_summary,
)

__all__ = [
    "ConversationalVocab",
    "ConversationalPilotDataset",
    "collate_conversational_pilot",
    "PositionalEncoding",
    "VisualToGlossCTCModel",
    "compute_conv1d_output_lengths",
    "MaskedBiGRUCTCModel",
    "Attention",
    "GlossToEnglishSeq2Seq",
    "TwoStageConversationalPipeline",
    "GLOSS_CANONICALIZATION_AUDIT",
    "SEQUENCE_ANNOTATION_OVERRIDES",
    "StageACleanGlossVocab",
    "canonicalize_gloss",
    "strip_raw_gloss_tokens",
    "AUTHORITATIVE_REGISTER_REL",
    "GovernanceRegistry",
    "GovernanceViolationError",
    "ManifestGovernanceReport",
    "RegisterEntry",
    "SampleGovernanceDecision",
    "SupersededRegisterError",
    "build_checkpoint_provenance_record",
    "build_derived_feature_provenance",
    "canonicalize_source_video_key",
    "get_authoritative_registry",
    "NativePilotIntakeValidator",
    "PilotIntakeValidationReport",
    "PilotSampleValidationResult",
    "PilotSplitAssessment",
    "REQUIRED_PILOT_MANIFEST_COLUMNS",
    "compute_file_sha256",
    "is_valid_pseudonymous_signer_id",
    "render_human_readable_summary",
]
