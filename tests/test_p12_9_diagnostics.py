"""Phase 12.9 Automated Unit Tests for CTC Forward-Backward, Viterbi & Prefix Beam Search."""

import math
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT.parent))
sys.path.insert(0, str(PROJECT_ROOT))

from SignBridgeAI.src.conversational.p12_9_ctc_analysis import (
    assign_normalized_time_bin,
    ctc_forward_backward_and_viterbi,
    ctc_prefix_beam_search,
)


def test_ctc_forward_backward_matches_pytorch_ctcloss():
    torch.manual_seed(42)
    T, V = 18, 12
    for target in [[1, 2, 3], [2, 2, 5], [4]]:
        logits = torch.randn(T, V, dtype=torch.float64)
        log_probs_t = F.log_softmax(logits, dim=-1)

        # PyTorch CTCLoss reference
        ctc = nn.CTCLoss(blank=0, reduction="sum", zero_infinity=False)
        tgt_t = torch.tensor(target, dtype=torch.long).unsqueeze(0)
        in_len = torch.tensor([T], dtype=torch.long)
        tgt_len = torch.tensor([len(target)], dtype=torch.long)
        nll_pytorch = float(ctc(log_probs_t.unsqueeze(1), tgt_t, in_len, tgt_len).item())

        res = ctc_forward_backward_and_viterbi(log_probs_t.numpy(), target, blank_id=0)
        nll_ours = -res["total_log_likelihood"]
        assert abs(nll_ours - nll_pytorch) < 1e-6, f"CTC mismatch: {nll_ours} vs {nll_pytorch}"

        # Posteriors must sum to 1.0 at every valid frame and non-negative
        gamma = res["gamma"]
        assert np.all(gamma >= 0.0)
        assert np.allclose(gamma.sum(axis=1), np.ones(T), atol=1e-6)
        assert np.allclose(
            res["blank_posterior_per_frame"] + res["lexical_posterior_per_frame"],
            np.ones(T),
            atol=1e-6,
        )


def test_ctc_viterbi_path_validity_and_score_consistency():
    # Construct deterministic logits favoring [blank, 3, 3, blank, 5, blank]
    T, V = 6, 8
    probs = np.full((T, V), 1e-4, dtype=np.float64)
    probs[0, 0] = 0.99
    probs[1, 3] = 0.99
    probs[2, 3] = 0.99
    probs[3, 0] = 0.99
    probs[4, 5] = 0.99
    probs[5, 0] = 0.99
    probs /= probs.sum(axis=1, keepdims=True)
    lp = np.log(probs)

    res = ctc_forward_backward_and_viterbi(lp, [3, 5], blank_id=0)
    assert res["viterbi_token_path"] == [0, 3, 3, 0, 5, 0]
    alns = res["token_alignments"]
    assert len(alns) == 2
    assert alns[0]["viterbi_start_frame"] == 1 and alns[0]["viterbi_end_frame"] == 2
    assert alns[0]["viterbi_duration"] == 2
    assert alns[1]["viterbi_start_frame"] == 4 and alns[1]["viterbi_end_frame"] == 4
    assert alns[1]["viterbi_duration"] == 1
    assert res["viterbi_log_prob"] <= res["total_log_likelihood"] + 1e-9


def test_ctc_viterbi_repeated_target_requires_intervening_blank():
    # Even if token 2 has peak across frames 1..3, target [2, 2] MUST visit intermediate blank state!
    T, V = 5, 6
    probs = np.full((T, V), 1e-3, dtype=np.float64)
    probs[:, 2] = 0.70
    probs[2, 0] = 0.25  # frame 2 blank bridge
    probs /= probs.sum(axis=1, keepdims=True)
    res = ctc_forward_backward_and_viterbi(np.log(probs), [2, 2], blank_id=0)
    path = res["viterbi_state_path"]
    # States: 0=blank, 1=tok2, 2=blank, 3=tok2, 4=blank
    # Must contain state 1, state 2 (blank), and state 3!
    assert 1 in path and 2 in path and 3 in path
    assert res["token_alignments"][0]["viterbi_end_frame"] < res["token_alignments"][1]["viterbi_start_frame"]


def test_ctc_prefix_beam_search_handles_splits_and_repeats():
    # Sum of probabilities across blank-separated alignments beats single-frame argmax when
    # two paths [0, 2, 0] and [2, 0, 0] collapse to [2], while [0, 3, 0] doesn't split.
    T, V = 4, 5
    probs = np.array([
        [0.45, 0.01, 0.50, 0.03, 0.01],  # t=0: slight fav to 2, high blank
        [0.45, 0.01, 0.45, 0.08, 0.01],  # t=1: blank/2 tie
        [0.45, 0.01, 0.05, 0.48, 0.01],  # t=2: 3 slightly ahead
        [0.90, 0.01, 0.03, 0.05, 0.01],  # t=3: blank
    ], dtype=np.float64)
    probs /= probs.sum(axis=1, keepdims=True)
    res = ctc_prefix_beam_search(np.log(probs), beam_width=10, blank_id=0, prune_top_vocab=5)
    assert isinstance(res["token_ids"], list)
    assert len(res["token_ids"]) >= 1
    assert math.isfinite(res["log_prob"])

    # Also test exact recovery of simple [2, 2] separated by blank
    probs2 = np.full((3, 5), 1e-4)
    probs2[0, 2] = 0.95
    probs2[1, 0] = 0.95
    probs2[2, 2] = 0.95
    probs2 /= probs2.sum(axis=1, keepdims=True)
    res2 = ctc_prefix_beam_search(np.log(probs2), beam_width=5, blank_id=0, prune_top_vocab=5)
    assert res2["token_ids"] == [2, 2]


def test_time_bin_and_bucket_helpers():
    assert assign_normalized_time_bin(0, 20) == "first_10"
    assert assign_normalized_time_bin(19, 20) == "final_10"
    assert assign_normalized_time_bin(10, 20) == "25_to_75"
    assert stratify_length_bucket_fn(8) == "very_short_le8"
    assert stratify_length_bucket_fn(12) == "short_9_14"
    assert stratify_length_bucket_fn(20) == "medium_15_22"
    assert stratify_length_bucket_fn(25) == "long_ge23"


def stratify_length_bucket_fn(x: int) -> str:
    from SignBridgeAI.src.conversational.p12_9_ctc_analysis import stratify_length_bucket
    return stratify_length_bucket(x)
