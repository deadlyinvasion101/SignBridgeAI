"""Unit tests for Phase 12.10 Isolated ISL Visual Pretraining & Backbone Transfer."""

import sys
from pathlib import Path
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.p12_8_build_data_and_v2 import normalize_raw_sequence_to_300d
from SignBridgeAI.src.conversational.models import MaskedBiGRUCTCModel
from SignBridgeAI.src.conversational.p12_10_pretraining import (
    IsolatedV2BackboneClassifier,
    resolve_stage_a_gloss_mapping,
    transfer_backbone_to_ctc_model,
)


def test_isolated_backbone_padding_and_batch_invariance():
    torch.manual_seed(42)
    model = IsolatedV2BackboneClassifier(num_classes=66, dropout=0.0)
    model.eval()

    x1 = torch.randn(1, 17, 300)
    x2 = torch.randn(1, 31, 300)
    l1 = torch.tensor([17], dtype=torch.long)
    l2 = torch.tensor([31], dtype=torch.long)

    with torch.no_grad():
        lg1_single, pool1_single = model(x1, l1)
        lg2_single, pool2_single = model(x2, l2)

        x_pad = torch.zeros(2, 40, 300)
        x_pad[0, :17, :] = x1[0]
        x_pad[1, :31, :] = x2[0]
        # Corrupt padded region to ensure masking prevents any contamination
        x_pad[0, 17:, :] = 999.0
        x_pad[1, 31:, :] = -999.0
        lens_b = torch.tensor([17, 31], dtype=torch.long)
        mask_b = model.build_length_mask(lens_b, 40)

        lg_batch, pool_batch = model(x_pad, lens_b, mask_b)

    assert (lg_batch[0] - lg1_single[0]).abs().max().item() < 1e-5
    assert (lg_batch[1] - lg2_single[0]).abs().max().item() < 1e-5
    assert (pool_batch[0] - pool1_single[0]).abs().max().item() < 1e-5


def test_transfer_backbone_only_and_preserve_fresh_ctc_head():
    torch.manual_seed(7)
    iso = IsolatedV2BackboneClassifier(num_classes=66, dropout=0.2)
    torch.manual_seed(99)
    ctc = MaskedBiGRUCTCModel(vocab_size=275, dropout=0.2)

    orig_head_w = ctc.classifier.weight.detach().clone()
    orig_head_b = ctc.classifier.bias.detach().clone()

    audit = transfer_backbone_to_ctc_model(iso.state_dict(), ctc)
    assert audit["transferred_count"] > 0
    assert audit["max_transfer_diff"] == 0.0
    assert "isolated_head.weight" in audit["ignored_source_keys"]
    assert "isolated_head.bias" in audit["ignored_source_keys"]
    assert audit["fresh_initialized_keys"] == ["classifier.bias", "classifier.weight"]
    assert torch.equal(ctc.classifier.weight, orig_head_w)
    assert torch.equal(ctc.classifier.bias, orig_head_b)

    # Identical temporal BiGRU outputs under eval mode
    iso.eval()
    ctc.eval()
    x = torch.randn(2, 24, 300)
    lens = torch.tensor([24, 15], dtype=torch.long)
    with torch.no_grad():
        gru_iso, _, _ = iso.encode_temporal(x, lens)
        h_proj, _ = ctc.project_and_mask(x, lens)
        h_conv, sub_l, out_m = ctc.conv_subsample_and_mask(h_proj, lens)
        packed = torch.nn.utils.rnn.pack_padded_sequence(
            h_conv, sub_l.cpu(), batch_first=True, enforce_sorted=False
        )
        gru_ctc, _ = torch.nn.utils.rnn.pad_packed_sequence(
            ctc.gru(packed)[0], batch_first=True, total_length=h_conv.size(1)
        )
        gru_ctc = gru_ctc.masked_fill(~out_m.unsqueeze(-1), 0.0)
    assert (gru_iso - gru_ctc).abs().max().item() < 1e-6


def test_v2_hybrid_300d_velocity_after_spatial_norm():
    # Static upper-body + hand pose repeated over 5 frames must yield exact zero velocity
    raw = np.zeros((5, 50, 3), dtype=np.float32)
    raw[:, 0, :2] = [0.4, 0.3]  # left shoulder
    raw[:, 1, :2] = [0.6, 0.3]  # right shoulder
    raw[:, 6, :2] = [0.42, 0.7]  # left hip
    raw[:, 7, :2] = [0.58, 0.7]  # right hip
    raw[:, 8:, :2] = 0.5
    v2, _ = normalize_raw_sequence_to_300d(raw, mode="v2")
    assert v2.shape == (5, 300)
    assert np.allclose(v2[:, 150:], 0.0, atol=1e-7)

    # Moving pose yields exact finite diff of V2 spatial coordinates
    raw[2:, 8, 0] += 0.1
    v2_m, _ = normalize_raw_sequence_to_300d(raw, mode="v2")
    assert np.allclose(v2_m[1:, 150:], v2_m[1:, :150] - v2_m[:-1, :150], atol=1e-6)


def test_strict_gloss_mapping_rules():
    vocab = {"HAPPY", "COLOR", "BIG", "GOOD", "TRAIN", "YOU", "PHONE"}
    assert resolve_stage_a_gloss_mapping("Adjectives/3. happy", vocab)[0] == "HAPPY"
    assert resolve_stage_a_gloss_mapping("Colours/57. Colour", vocab)[0] == "COLOR"
    assert resolve_stage_a_gloss_mapping("Adjectives/83. big large", vocab)[0] == "BIG"
    # Compound/variant safety: must NOT auto-merge
    assert resolve_stage_a_gloss_mapping("Greetings/51. Good Morning", vocab)[0] is None
    assert resolve_stage_a_gloss_mapping("Places/21. Train Station", vocab)[0] is None
    assert resolve_stage_a_gloss_mapping("Pronouns/46. you (plural)", vocab)[0] is None
    assert resolve_stage_a_gloss_mapping("Electronics/54. Cell phone", vocab)[0] is None
