"""SignBridge AI — Phase 12.10 Isolated ISL Visual Pretraining & Compatible CTC Transfer.

Strict architectural compatibility with Stage A MaskedBiGRUCTCModel:
  Linear(300 -> 128) -> LayerNorm(128) -> Mask
  -> Conv1d(128 -> 128, k=5, s=2, p=2) -> LayerNorm(128) -> ReLU -> Dropout(0.2) -> Mask
  -> Packed 2-Layer BiGRU(hidden=128) -> Mask
  -> Masked Mean Pooling (for isolated pretraining ONLY) -> Isolated Classifier Head

When transferring to MaskedBiGRUCTCModel:
  - Transfers ONLY: input_linear, input_norm, conv1d, conv_norm, gru
  - Does NOT transfer: isolated_head, isolated vocabulary
  - Stage A initializes a fresh classifier: Linear(256 -> 275)
"""

import re
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn

from .models import MaskedBiGRUCTCModel, compute_conv1d_output_lengths

# Explicitly verified 1-to-1 class label -> Stage A canonical gloss overrides.
# Only merge spelling variants or independently verified identical meanings.
VERIFIED_ISOLATED_TO_STAGE_A_ALIASES: Dict[str, Dict[str, str]] = {
    "Colours/57. Colour": {
        "canonical_gloss": "COLOR",
        "reason": "UK/US spelling variant ('Colour' == 'COLOR' in ISLVT SR 40/41/51).",
    },
    "Adjectives/83. big large": {
        "canonical_gloss": "BIG",
        "reason": "AI4Bharat INCLUDE-50 official label_map maps 'Adjectives/83. big large' to 'Big'.",
    },
}

# Verified non-merges preserved separately so visually/linguistically distinct signs
# are never conflated with Stage A tokens.
VERIFIED_NON_MERGE_NOTES: Dict[str, str] = {
    "Greetings/49. How are you": "Multi-word conversational greeting sign; do not merge into HOW or YOU.",
    "Greetings/51. Good Morning": "Compound greeting sign; do not merge into GOOD.",
    "Greetings/52. Good afternoon": "Compound greeting sign; do not merge into GOOD.",
    "Greetings/53. Good evening": "Compound greeting sign; do not merge into GOOD.",
    "Greetings/54. Good night": "Compound greeting sign; do not merge into GOOD.",
    "Greetings/55. Thank you": "Compound politeness sign; do not merge into THANK or YOU.",
    "Electronics/54. Cell phone": "Specific object sign alongside Home/44. Telephone; unverified match to Stage A PHONE.",
    "Means_of_Transportation/16. train ticket": "Compound sign; do not merge into TRAIN or TICKETS.",
    "Places/21. Train Station": "Compound place sign; do not merge into TRAIN.",
    "Pronouns/46. you (plural)": "Plural second-person pronoun sign; distinct from singular Pronouns/41. you.",
    "Clothes/43. Pant": "Singular label vs Stage A plural PANTS; not auto-merged without visual verification.",
    "Animals/4. Bird": "Singular vs Stage A plural BIRDS; not auto-merged without visual verification.",
    "Adjectives/25. soft": "Adjective vs Stage A adverb SOFTLY; kept separate.",
    "Adjectives/85. slow": "Base adjective vs Stage A comparative SLOWER; kept separate.",
    "Greetings/56. Pleased": "Distinct lexical item from Stage A PLEASE.",
}

BACKBONE_MODULE_PREFIXES = (
    "input_linear.",
    "input_norm.",
    "conv1d.",
    "conv_norm.",
    "gru.",
)


def parse_include_folder_raw_label(folder_rel: str) -> str:
    """Strip category prefix and leading numeric index (e.g. 'Adjectives/3. happy' -> 'happy')."""
    leaf = folder_rel.replace("\\", "/").split("/")[1]
    return re.sub(r"^\d+\.\s*", "", leaf).strip()


def resolve_stage_a_gloss_mapping(
    folder_rel: str, stage_a_lexical_tokens: set
) -> Tuple[Optional[str], str]:
    """Map an INCLUDE/Pilot25 class folder strictly to a Stage A canonical gloss if verified.

    Returns:
        (canonical_stage_a_gloss_or_None, mapping_status_note)
    """
    norm_folder = folder_rel.replace("\\", "/")
    raw_label = parse_include_folder_raw_label(norm_folder)
    upper_label = raw_label.upper()

    if norm_folder in VERIFIED_ISOLATED_TO_STAGE_A_ALIASES:
        info = VERIFIED_ISOLATED_TO_STAGE_A_ALIASES[norm_folder]
        canon = info["canonical_gloss"]
        if canon in stage_a_lexical_tokens:
            return canon, f"verified_alias: {info['reason']}"

    if upper_label in stage_a_lexical_tokens:
        return upper_label, "exact_lexical_match"

    if norm_folder in VERIFIED_NON_MERGE_NOTES:
        return None, f"unmerged_isolated_only: {VERIFIED_NON_MERGE_NOTES[norm_folder]}"

    return None, "isolated_only_not_in_stage_a_vocab"


class IsolatedV2BackboneClassifier(nn.Module):
    """Isolated ISL visual classifier using the exact Stage A MaskedBiGRUCTCModel backbone."""

    def __init__(
        self,
        num_classes: int,
        input_dim: int = 300,
        d_model: int = 128,
        conv_kernel_size: int = 5,
        conv_stride: int = 2,
        conv_padding: int = 2,
        conv_dilation: int = 1,
        gru_hidden_size: int = 128,
        gru_num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.conv_kernel_size = conv_kernel_size
        self.conv_stride = conv_stride
        self.conv_padding = conv_padding
        self.conv_dilation = conv_dilation
        self.gru_hidden_size = gru_hidden_size
        self.gru_num_layers = gru_num_layers
        self.dropout_p = dropout
        self.num_classes = num_classes

        # Shared compatible backbone submodules (identical names & shapes to MaskedBiGRUCTCModel)
        self.input_linear = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.conv1d = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=conv_kernel_size,
            stride=conv_stride,
            padding=conv_padding,
            dilation=conv_dilation,
        )
        self.conv_norm = nn.LayerNorm(d_model)
        self.conv_act = nn.ReLU()
        self.temporal_dropout = nn.Dropout(p=dropout)
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_num_layers > 1 else 0.0,
        )

        # Isolated-only classification head (never transferred to Stage A CTC)
        self.pool_dropout = nn.Dropout(p=dropout)
        self.isolated_head = nn.Linear(gru_hidden_size * 2, num_classes)

    @staticmethod
    def build_length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return positions < lengths.unsqueeze(1)

    def get_subsampled_lengths(self, feature_lengths: torch.Tensor) -> torch.Tensor:
        return compute_conv1d_output_lengths(
            feature_lengths,
            kernel_size=self.conv_kernel_size,
            stride=self.conv_stride,
            padding=self.conv_padding,
            dilation=self.conv_dilation,
        )

    def encode_temporal(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        feature_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run exact Stage A visual backbone with strict padding masking."""
        in_mask = self.build_length_mask(feature_lengths, features.size(1))
        if feature_mask is not None and feature_mask.shape == in_mask.shape:
            if not torch.equal(feature_mask.bool().to(in_mask.device), in_mask):
                raise ValueError("feature_mask does not match feature_lengths")

        h = self.input_linear(features)
        h = self.input_norm(h)
        h = h.masked_fill(~in_mask.unsqueeze(-1), 0.0)

        h_conv = self.conv1d(h.transpose(1, 2)).transpose(1, 2)
        sub_lengths = self.get_subsampled_lengths(feature_lengths)
        out_mask = self.build_length_mask(sub_lengths, h_conv.size(1))
        h_conv = self.conv_norm(h_conv)
        h_conv = self.conv_act(h_conv)
        h_conv = self.temporal_dropout(h_conv)
        h_conv = h_conv.masked_fill(~out_mask.unsqueeze(-1), 0.0)

        T_out = h_conv.size(1)
        packed = nn.utils.rnn.pack_padded_sequence(
            h_conv,
            sub_lengths.detach().cpu().clamp(min=1),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_out, _ = self.gru(packed)
        gru_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out,
            batch_first=True,
            total_length=T_out,
        )
        gru_out = gru_out.masked_fill(~out_mask.unsqueeze(-1), 0.0)
        return gru_out, sub_lengths, out_mask

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        feature_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass using masked mean pooling over valid BiGRU timesteps."""
        gru_out, _, out_mask = self.encode_temporal(features, feature_lengths, feature_mask)
        mask_f = out_mask.unsqueeze(-1).to(gru_out.dtype)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        pooled = (gru_out * mask_f).sum(dim=1) / denom
        logits = self.isolated_head(self.pool_dropout(pooled))
        return logits, pooled


def transfer_backbone_to_ctc_model(
    isolated_state_dict: Dict[str, torch.Tensor],
    ctc_model: MaskedBiGRUCTCModel,
) -> Dict[str, object]:
    """Transfer ONLY compatible visual backbone weights into MaskedBiGRUCTCModel.

    Verifies exact parameter names, shapes, and non-transfer of isolated head weights.
    """
    ctc_state = ctc_model.state_dict()
    expected_backbone_keys = sorted(
        k for k in ctc_state.keys() if k.startswith(BACKBONE_MODULE_PREFIXES)
    )
    if not expected_backbone_keys:
        raise RuntimeError("No compatible backbone keys found in MaskedBiGRUCTCModel")

    transferred_keys: List[str] = []
    ignored_source_keys: List[str] = []
    shape_checks: Dict[str, Tuple[List[int], List[int]]] = {}

    new_ctc_state = {k: v.clone() for k, v in ctc_state.items()}
    for src_k, src_v in isolated_state_dict.items():
        if src_k.startswith(BACKBONE_MODULE_PREFIXES):
            if src_k not in ctc_state:
                raise KeyError(f"Backbone key {src_k} missing in target CTC model")
            if tuple(src_v.shape) != tuple(ctc_state[src_k].shape):
                raise ValueError(
                    f"Shape mismatch on {src_k}: {tuple(src_v.shape)} vs {tuple(ctc_state[src_k].shape)}"
                )
            new_ctc_state[src_k] = src_v.detach().clone().to(ctc_state[src_k].dtype)
            transferred_keys.append(src_k)
            shape_checks[src_k] = (list(src_v.shape), list(ctc_state[src_k].shape))
        else:
            ignored_source_keys.append(src_k)

    missing = set(expected_backbone_keys) - set(transferred_keys)
    if missing:
        raise RuntimeError(f"Incomplete backbone transfer; missing keys: {sorted(missing)}")

    fresh_initialized_keys = sorted(set(ctc_state.keys()) - set(transferred_keys))
    if not any(k.startswith("classifier.") for k in fresh_initialized_keys):
        raise RuntimeError("Stage A classifier head must remain freshly initialized")

    ctc_model.load_state_dict(new_ctc_state, strict=True)

    # Bitwise/exact numerical verification after loading
    loaded_state = ctc_model.state_dict()
    max_transfer_diff = 0.0
    for k in transferred_keys:
        diff = float((loaded_state[k].cpu() - isolated_state_dict[k].cpu()).abs().max().item())
        max_transfer_diff = max(max_transfer_diff, diff)
        if diff != 0.0:
            raise RuntimeError(f"Transferred tensor mismatch for {k}: max_diff={diff}")

    return {
        "transferred_keys": sorted(transferred_keys),
        "transferred_count": len(transferred_keys),
        "fresh_initialized_keys": fresh_initialized_keys,
        "ignored_source_keys": sorted(ignored_source_keys),
        "max_transfer_diff": max_transfer_diff,
        "shape_checks": shape_checks,
        "transferred_param_tensors_total": sum(int(loaded_state[k].numel()) for k in transferred_keys),
        "fresh_head_param_tensors_total": sum(int(loaded_state[k].numel()) for k in fresh_initialized_keys),
    }
