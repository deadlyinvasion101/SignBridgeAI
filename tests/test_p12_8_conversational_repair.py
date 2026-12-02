"""Phase 12.8 Automated Verification Tests (Padding Invariance, BiGRU Packing, CTC & Data Integrity)."""

import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational.models import (
    MaskedBiGRUCTCModel,
    compute_conv1d_output_lengths,
)
from SignBridgeAI.src.conversational.p12_8_vocab import (
    StageACleanGlossVocab,
    canonicalize_gloss,
    strip_raw_gloss_tokens,
)
from SignBridgeAI.scripts.p12_8_train_and_eval import StageAP128Dataset, collate_stage_a_p12_8


def _make_model(vocab_size: int = 30) -> MaskedBiGRUCTCModel:
    torch.manual_seed(123)
    model = MaskedBiGRUCTCModel(
        input_dim=300,
        d_model=128,
        conv_kernel_size=5,
        conv_stride=2,
        conv_padding=2,
        conv_dilation=1,
        gru_hidden_size=128,
        gru_num_layers=2,
        dropout=0.2,
        vocab_size=vocab_size,
        blank_id=0,
        zero_infinity=False,
    )
    model.eval()
    return model


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


# ==============================================================================
# 1. Padding, Masking, Conv1D & BiGRU Packing Invariance Tests
# ==============================================================================
def test_zero_projection_output_at_padded_positions_after_masking():
    model = _make_model()
    B, T = 4, 35
    lengths = torch.tensor([35, 19, 12, 7], dtype=torch.long)
    features = torch.randn(B, T, 300)
    for b, L in enumerate(lengths.tolist()):
        features[b, L:, :] = 0.0

    # Verify raw Linear + LayerNorm WITHOUT mask is indeed non-zero on zeros
    with torch.no_grad():
        raw_h = model.input_norm(model.input_linear(features))
        assert raw_h[1, 19:, :].abs().max().item() > 1.0

        # Masked projection MUST be strictly 0.0 on all padded positions
        h_masked, in_mask = model.project_and_mask(features, lengths)
        for b, L in enumerate(lengths.tolist()):
            assert bool(in_mask[b, :L].all())
            assert not bool(in_mask[b, L:].any())
            if L < T:
                assert float(h_masked[b, L:, :].abs().max().item()) == 0.0


def test_exact_conv1d_output_length_calculations():
    conv = nn.Conv1d(128, 128, kernel_size=5, stride=2, padding=2, dilation=1)
    for L_in in range(1, 65):
        x = torch.randn(1, 128, L_in)
        y = conv(x)
        expected = compute_conv1d_output_lengths(torch.tensor([L_in]), kernel_size=5, stride=2, padding=2, dilation=1)
        assert int(expected.item()) == y.shape[2], f"Mismatch for L_in={L_in}: expected={expected.item()} vs {y.shape[2]}"


def test_padding_independence_of_valid_convolution_outputs():
    model = _make_model()
    torch.manual_seed(7)
    seq_a = torch.randn(17, 300)  # odd length
    seq_b = torch.randn(24, 300)  # even length
    filler = torch.randn(120, 300)

    # Batched vs single through Conv1D + LayerNorm + Mask stage
    batch = torch.zeros(3, 120, 300)
    batch[0, :17] = seq_a
    batch[1, :24] = seq_b
    batch[2, :120] = filler
    lens_batch = torch.tensor([17, 24, 120], dtype=torch.long)

    with torch.no_grad():
        hp_b, _ = model.project_and_mask(batch, lens_batch)
        hc_b, sub_b, mask_b = model.conv_subsample_and_mask(hp_b, lens_batch)

        for idx, (seq, L) in enumerate([(seq_a, 17), (seq_b, 24)]):
            l_1 = torch.tensor([L], dtype=torch.long)
            hp_1, _ = model.project_and_mask(seq.unsqueeze(0), l_1)
            hc_1, sub_1, _ = model.conv_subsample_and_mask(hp_1, l_1)
            L_out = int(sub_1[0].item())
            assert L_out == int(sub_b[idx].item())
            diff = float((hc_b[idx, :L_out, :] - hc_1[0, :L_out, :]).abs().max().item())
            assert diff < 1e-5, f"Conv output perturbed by padding for L={L}: max diff {diff}"
            assert float(hc_b[idx, L_out:, :].abs().max().item()) == 0.0
            assert not bool(mask_b[idx, L_out:].any())


def test_mixed_length_and_long_batch_invariance_bs1_vs_bs16():
    model = _make_model()
    vocab = StageACleanGlossVocab(["HELLO", "YOU", "FOOD", "GOOD", "WATER", "COLD"])
    torch.manual_seed(99)

    # Target sequence of length 18 tested under:
    # (1) bs=1 unpadded, (2) mixed bs=16 (max_T=50), (3) long batch containing T=400 sequence
    target_seq = torch.randn(18, 300)

    # (1) Single sequence bs=1
    with torch.no_grad():
        _, lg_single = model(target_seq.unsqueeze(0), torch.tensor([18]))
        dec_single = model.decode_greedy(lg_single, torch.tensor([18]), vocab)[0]

        # (2) Mixed bs=16
        bs16_lens = torch.tensor([18, 5, 42, 31, 9, 50, 27, 13, 49, 22, 8, 36, 19, 44, 15, 29], dtype=torch.long)
        bs16_feats = torch.zeros(16, int(bs16_lens.max().item()), 300)
        bs16_feats[0, :18] = target_seq
        for i in range(1, 16):
            bs16_feats[i, : bs16_lens[i]] = torch.randn(int(bs16_lens[i].item()), 300)
        _, lg_bs16 = model(bs16_feats, bs16_lens)
        dec_bs16 = model.decode_greedy(lg_bs16, bs16_lens, vocab)[0]

        # (3) Batch with much longer sequence (T=400) placed at index 0, target at index 2
        long_lens = torch.tensor([400, 12, 18, 250], dtype=torch.long)
        long_feats = torch.zeros(4, 400, 300)
        long_feats[0, :400] = torch.randn(400, 300)
        long_feats[1, :12] = torch.randn(12, 300)
        long_feats[2, :18] = target_seq
        long_feats[3, :250] = torch.randn(250, 300)
        _, lg_long = model(long_feats, long_lens)
        dec_long = model.decode_greedy(lg_long, long_lens, vocab)[2]

    L_out = int(model.get_subsampled_lengths(torch.tensor([18])).item())
    diff_1_vs_16 = float((lg_single[0, :L_out] - lg_bs16[0, :L_out]).abs().max().item())
    diff_1_vs_long = float((lg_single[0, :L_out] - lg_long[2, :L_out]).abs().max().item())

    assert diff_1_vs_16 < 1e-5, f"bs=1 vs bs=16 diff {diff_1_vs_16} >= 1e-5"
    assert diff_1_vs_long < 1e-5, f"bs=1 vs long-batch diff {diff_1_vs_long} >= 1e-5"
    assert dec_single["argmax_ids"] == dec_bs16["argmax_ids"] == dec_long["argmax_ids"]
    assert dec_single["gloss"] == dec_bs16["gloss"] == dec_long["gloss"]


def test_real_dataset_bs1_vs_bs16_invariance():
    manifest_p = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
    vocab_p = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_gloss_vocab.json"
    with open(vocab_p, "r", encoding="utf-8") as f:
        vocab = StageACleanGlossVocab.from_dict(json.load(f))

    ds = StageAP128Dataset(manifest_p, "val", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=True)
    batch = collate_stage_a_p12_8([ds[i] for i in range(16)])
    model = _make_model(vocab_size=len(vocab))

    with torch.no_grad():
        _, lg_b = model(batch["features"], batch["feature_lengths"], batch["feature_mask"])
        eff = model.get_subsampled_lengths(batch["feature_lengths"])
        dec_b = model.decode_greedy(lg_b, batch["feature_lengths"], vocab)
        for i in range(16):
            L = int(batch["feature_lengths"][i].item())
            Lo = int(eff[i].item())
            _, lg_1 = model(batch["features"][i : i + 1, :L, :], batch["feature_lengths"][i : i + 1])
            dec_1 = model.decode_greedy(lg_1, batch["feature_lengths"][i : i + 1], vocab)[0]
            diff = float((lg_b[i, :Lo] - lg_1[0, :Lo]).abs().max().item())
            assert diff < 1e-5, f"Real sample {i} logit diff {diff} >= 1e-5"
            assert dec_b[i]["argmax_ids"] == dec_1["argmax_ids"]
            assert dec_b[i]["gloss"] == dec_1["gloss"]


def test_bigru_packed_sequence_backward_isolation_from_adversarial_padding():
    """Verify padded frames after sub_lengths cannot affect valid backward BiGRU states."""
    model = _make_model()
    torch.manual_seed(55)
    valid_a = torch.randn(10, 128)
    valid_b = torch.randn(30, 128)
    sub_lens = torch.tensor([10, 30], dtype=torch.long)

    # Case 1: clean zero after step 10
    h1 = torch.zeros(2, 30, 128)
    h1[0, :10] = valid_a
    h1[1, :30] = valid_b

    # Case 2: huge adversarial values (+1e4) written into padded frames [10:30] of sample 0
    h2 = h1.clone()
    h2[0, 10:, :] = 1e4

    with torch.no_grad():
        p1 = nn.utils.rnn.pack_padded_sequence(h1, sub_lens.cpu(), batch_first=True, enforce_sorted=False)
        o1, _ = model.gru(p1)
        u1, _ = nn.utils.rnn.pad_packed_sequence(o1, batch_first=True, total_length=30)

        p2 = nn.utils.rnn.pack_padded_sequence(h2, sub_lens.cpu(), batch_first=True, enforce_sorted=False)
        o2, _ = model.gru(p2)
        u2, _ = nn.utils.rnn.pad_packed_sequence(o2, batch_first=True, total_length=30)

    assert float((u1[0, :10] - u2[0, :10]).abs().max().item()) == 0.0
    assert float(u1[0, 10:].abs().max().item()) == 0.0
    assert float(u2[0, 10:].abs().max().item()) == 0.0

    # End-to-end adversarial padding check: replacing 0.0 pad with 1e3 must not change valid logits
    feats_clean = torch.zeros(2, 24, 300)
    feats_clean[0, :12] = torch.randn(12, 300)
    feats_clean[1, :24] = torch.randn(24, 300)
    feats_adv = feats_clean.clone()
    feats_adv[0, 12:, :] = 1e3
    lens_adv = torch.tensor([12, 24], dtype=torch.long)
    with torch.no_grad():
        _, lg_clean = model(feats_clean, lens_adv)
        _, lg_adv = model(feats_adv, lens_adv)
    assert float((lg_clean[0, :6] - lg_adv[0, :6]).abs().max().item()) == 0.0

    # CUDA FP32 invariance check (with TF32 disabled matching trainer)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        dev = torch.device("cuda")
        m_gpu = model.to(dev)
        f_gpu = feats_clean.to(dev)
        l_gpu = lens_adv.to(dev)
        with torch.no_grad():
            _, lg_b = m_gpu(f_gpu, l_gpu)
            _, lg_1 = m_gpu(f_gpu[0:1, :12, :], l_gpu[0:1])
        assert float((lg_b[0, :6] - lg_1[0, :6]).abs().max().item()) < 1e-5
        model.to("cpu")


# ==============================================================================
# 2. CTC Feasibility, Targets, OOV & Vocabulary Integrity Tests
# ==============================================================================
def test_ctc_target_lengths_and_no_invalid_samples_reach_loss():
    manifest_p = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
    vocab_p = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_gloss_vocab.json"
    df = pd.read_csv(manifest_p)
    with open(vocab_p, "r", encoding="utf-8") as f:
        vocab = StageACleanGlossVocab.from_dict(json.load(f))

    # Vocab must have <BLANK>=0 and NO <UNK> / <PAD>
    assert vocab.blank_id == 0
    assert vocab.itos[0] == "<BLANK>"
    assert "<UNK>" not in vocab.stoi
    assert "<PAD>" not in vocab.stoi

    # Dataset must strictly exclude is_ctc_valid == False
    ds_train = StageAP128Dataset(MANIFEST_PATH := manifest_p, "train", vocab, require_in_vocab_for_ctc=True)
    assert len(ds_train) == int(((df["split"] == "train") & (df["is_ctc_valid"] == True)).sum())
    assert int((df["is_ctc_valid"] == False).sum()) == 3

    # Verify every train & CSLTR val sequence produces finite CTC loss with zero_infinity=False
    model = _make_model(vocab_size=len(vocab))
    ds_val_csltr = StageAP128Dataset(MANIFEST_PATH, "val", vocab, dataset_source="isl_csltr", require_in_vocab_for_ctc=True)
    for split_ds in [ds_train, ds_val_csltr]:
        for i in range(len(split_ds)):
            item = split_ds[i]
            eff = int(model.get_subsampled_lengths(torch.tensor([item["feature_length"]])).item())
            toks = item["canon_tokens"]
            repeats = sum(1 for k in range(len(toks) - 1) if toks[k] == toks[k + 1])
            assert eff >= len(toks) + repeats
            assert len(item["gloss_ids"]) == len(toks)

        loader = torch.utils.data.DataLoader(split_ds, batch_size=32, shuffle=False, collate_fn=collate_stage_a_p12_8)
        with torch.no_grad():
            for b in loader:
                lp, _ = model(b["features"], b["feature_lengths"], b["feature_mask"])
                loss = model.compute_loss(lp, b["gloss_ids"], b["feature_lengths"], b["gloss_lengths"])
                assert torch.isfinite(loss), "Non-finite CTC loss with zero_infinity=False!"


def test_oov_accounting_and_canonicalization():
    manifest_p = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
    vocab_p = PROJECT_ROOT / "checkpoints" / "experimental" / "conversational_stage_a_p12_8" / "stage_a_gloss_vocab.json"
    df = pd.read_csv(manifest_p)
    with open(vocab_p, "r", encoding="utf-8") as f:
        vocab = StageACleanGlossVocab.from_dict(json.load(f))

    # CSLTR val (signer 6) must have 0 OOV tokens
    csltr_val = df[(df["split"] == "val") & (df["dataset_source"] == "isl_csltr") & (df["is_ctc_valid"] == True)]
    assert int(csltr_val["oov_token_count"].sum()) == 0
    assert int(csltr_val["has_oov_tokens"].sum()) == 0

    # Requiring in-vocab on OOV sequences raises KeyError if forced to encode
    with pytest.raises(KeyError):
        vocab.encode_strict(["COMPLETELY_UNSEEN_TOKEN_XYZ"])

    # Canonicalization preserves raw and fixes documented variants
    canon_str, _, _ = canonicalize_gloss("CONGRATULATIIONS")
    assert canon_str == "CONGRATULATIONS"
    canon_str2, _, _ = canonicalize_gloss("i black coffe like")
    assert canon_str2 == "I BLACK COFFEE LIKE"
    canon_str3, _, _ = canonicalize_gloss("WHICH COLLEGESCHOOL ARE YOU FROM")
    assert canon_str3 == "WHICH COLLEGE SCHOOL YOU FROM"


# ==============================================================================
# 3. ISLVT Mapping, Deduplication, Feature Hygiene & Asset Protection Tests
# ==============================================================================
def test_islvt_corrected_mappings_and_no_sha256_duplicates():
    manifest_p = PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv"
    map_p = PROJECT_ROOT / "logs" / "p12_8_islvt_mapping_report.csv"
    df = pd.read_csv(manifest_p)
    df_map = pd.read_csv(map_p)

    # Full MOV audit has 152 files: 147 unique + 5 exact duplicates
    assert len(df_map) == 152
    assert int((df_map["duplicate_status"] == "unique_canonical").sum()) == 147
    assert int((df_map["duplicate_status"] == "exact_sha256_duplicate").sum()) == 5

    islvt = df[df["dataset_source"] == "islvt"]
    assert len(islvt) == 147
    assert islvt["sha256"].nunique() == 147, "Duplicate SHA256 files must not appear as separate recordings!"

    # Zero view split leaks across partitions
    assert int(islvt.groupby("sentence_id")["split"].nunique().max()) == 1

    # Verify all specific P12.7-audited view/duplicate fixes
    by_sid = {sid: set(grp["camera_view"]) for sid, grp in islvt.groupby("sentence_id")}
    assert by_sid["islvt_s002"] == {"frontal"}   # false copy side removed
    assert by_sid["islvt_s025"] == {"frontal"}
    assert by_sid["islvt_s074"] == {"frontal"}
    assert by_sid["islvt_s079"] == {"frontal"}   # corrected from side -> frontal
    assert by_sid["islvt_s004"] == {"side"}
    assert by_sid["islvt_s008"] == {"side"}
    assert by_sid["islvt_s043"] == {"side"}      # corrected from frontal -> side
    assert by_sid["islvt_s053"] == {"side"}      # false copy frontal removed
    assert by_sid["islvt_s064"] == {"side"}      # corrected from frontal -> side

    # Restored dual-view pairs & inverted labels
    for sr_num in [44, 46, 56, 58, 66, 71]:
        assert by_sid[f"islvt_s{sr_num:03d}"] == {"frontal", "side"}

    # Explicit checks on previously inverted filenames
    row44_f = islvt[(islvt["sentence_id"] == "islvt_s044") & (islvt["camera_view"] == "frontal")].iloc[0]
    row44_s = islvt[(islvt["sentence_id"] == "islvt_s044") & (islvt["camera_view"] == "side")].iloc[0]
    assert "(2)" in row44_f["source_video_id"]
    assert "(2)" not in row44_s["source_video_id"]

    row58_f = islvt[(islvt["sentence_id"] == "islvt_s058") & (islvt["camera_view"] == "frontal")].iloc[0]
    row58_s = islvt[(islvt["sentence_id"] == "islvt_s058") & (islvt["camera_view"] == "side")].iloc[0]
    assert row58_f["source_video_id"] == "58 pants old .MOV"
    assert row58_s["source_video_id"] == "58 pants  old .MOV"


def test_no_face_landmarks_in_feature_arrays_or_schemas():
    for schema_name in ["feature_schema_300d_v1_p12_8.json", "feature_schema_300d_v2_p12_8.json"]:
        with open(PROJECT_ROOT / "datasets" / "metadata" / schema_name, "r", encoding="utf-8") as f:
            schema = json.load(f)
        assert schema["facial_landmarks_included"] is False
        assert schema["nose_landmark_included"] is False
        pose_block = schema["layout_summary"]["spatial_positions"]["blocks"]["upper_body_pose"]
        assert pose_block["mediapipe_pose_indices"] == [11, 12, 13, 14, 15, 16, 23, 24]
        for col in schema["columns"][:24]:
            assert col["mediapipe_index"] in [11, 12, 13, 14, 15, 16, 23, 24]

    # Verify V1 and V2 feature directories both contain exact finite 300-D arrays
    df = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest_p12_8.csv")
    assert len(df) == 810
    for col_path in ["feature_path_v1", "feature_path_v2"]:
        for rel in df[col_path]:
            arr = np.load(PROJECT_ROOT / "datasets" / rel)
            assert arr.ndim == 2 and arr.shape[1] == 300
            assert arr.dtype == np.float32
            assert np.isfinite(arr).all()


def test_protected_checkpoints_and_p12_6_assets_immutable():
    expected = {
        "checkpoints/best.pt": "a34dd82261ff0b1076ae03118a13a951f4de647679326113e5ec69d5193ae721",
        "checkpoints/phase2_alphabet/best_alphabet_mlp.pt": "77bd5f0435238b1b7e371645ed3f8462b1c11989ad814a07bb60a2ee82df1860",
        "checkpoints/experimental/conversational_stage_a/stage_a_best.pt": "cd6962e8131142f8be35f725e96421f3b9a8debe34c67457f2d1ff09b12f3886",
    }
    for rel, h in expected.items():
        assert _sha256(PROJECT_ROOT / rel) == h

    # Original P12.5/P12.6 folder still has exact 808 arrays matching conversational_manifest.csv
    orig_df = pd.read_csv(PROJECT_ROOT / "datasets" / "metadata" / "conversational_manifest.csv")
    orig_npys = list((PROJECT_ROOT / "datasets" / "processed" / "conversational").glob("*.npy"))
    assert len(orig_df) == 808
    assert len(orig_npys) == 808
