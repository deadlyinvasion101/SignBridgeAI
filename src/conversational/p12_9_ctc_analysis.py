"""SignBridge AI — Phase 12.9 Exact CTC Forward-Backward, Viterbi & Prefix Beam Search.

All algorithms operate in log-probability space on valid unpadded subsampled
sequence frames [T, V] with blank_id=0. Strictly read-only diagnostic utilities.
"""

from collections import defaultdict
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch


NEG_INF = -1e30


def _logsumexp2(a: float, b: float) -> float:
    if a <= NEG_INF / 2 and b <= NEG_INF / 2:
        return NEG_INF
    m = a if a > b else b
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def _logsumexp3(a: float, b: float, c: float) -> float:
    m = max(a, b, c)
    if m <= NEG_INF / 2:
        return NEG_INF
    return m + math.log(math.exp(a - m) + math.exp(b - m) + math.exp(c - m))


def _logsumexp_list(vals: List[float]) -> float:
    m = max(vals)
    if m <= NEG_INF / 2:
        return NEG_INF
    return m + math.log(sum(math.exp(v - m) for v in vals))


def expand_ctc_states(target_ids: Sequence[int], blank_id: int = 0) -> List[int]:
    """Expand target sequence y[0..L-1] into 2L+1 CTC blank-interleaved states."""
    states = [blank_id]
    for tok in target_ids:
        states.append(int(tok))
        states.append(blank_id)
    return states


def ctc_forward_backward_and_viterbi(
    log_probs: np.ndarray,
    target_ids: Sequence[int],
    blank_id: int = 0,
) -> Dict:
    """Compute exact CTC forward-backward posteriors and Viterbi forced alignment.

    Args:
        log_probs: [T, V] log-probabilities over valid unpadded output timesteps.
        target_ids: Length-L sequence of valid lexical token IDs (> 0).
        blank_id: CTC blank index (default 0).

    Returns:
        Dictionary containing total log-likelihood, forward/backward matrices,
        state posteriors gamma [T, S], blank vs lexical proportions, entropy,
        Viterbi state path, and per-token alignment intervals/durations/confidences.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T, _ = lp.shape
    L = len(target_ids)
    if L == 0 or T < L:
        raise ValueError(f"Invalid CTC dimensions T={T}, L={L}")

    states = expand_ctc_states(target_ids, blank_id=blank_id)
    S = len(states)  # 2*L + 1

    # 1. Forward pass (log-space)
    alpha = np.full((T, S), NEG_INF, dtype=np.float64)
    alpha[0, 0] = lp[0, states[0]]
    if S > 1:
        alpha[0, 1] = lp[0, states[1]]

    for t in range(1, T):
        for u in range(S):
            emit = lp[t, states[u]]
            prev_vals = [alpha[t - 1, u]]
            if u >= 1:
                prev_vals.append(alpha[t - 1, u - 1])
            if u >= 2 and states[u] != blank_id and states[u] != states[u - 2]:
                prev_vals.append(alpha[t - 1, u - 2])
            alpha[t, u] = emit + _logsumexp_list(prev_vals)

    total_log_lik = _logsumexp2(alpha[T - 1, S - 1], alpha[T - 1, S - 2])

    # 2. Backward pass (log-space)
    beta = np.full((T, S), NEG_INF, dtype=np.float64)
    beta[T - 1, S - 1] = 0.0
    if S >= 2:
        beta[T - 1, S - 2] = 0.0

    for t in range(T - 2, -1, -1):
        for u in range(S):
            succ_vals = [lp[t + 1, states[u]] + beta[t + 1, u]]
            if u + 1 < S:
                succ_vals.append(lp[t + 1, states[u + 1]] + beta[t + 1, u + 1])
            if u + 2 < S and states[u + 2] != blank_id and states[u + 2] != states[u]:
                succ_vals.append(lp[t + 1, states[u + 2]] + beta[t + 1, u + 2])
            beta[t, u] = _logsumexp_list(succ_vals)

    # 3. State posteriors gamma[t, u] = P(state_t = u | X, y)
    log_gamma = alpha + beta - total_log_lik
    gamma = np.exp(np.clip(log_gamma, -700.0, 0.0))
    gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-15)

    # Frame-level blank vs lexical posterior mass under forced alignment
    blank_indices = list(range(0, S, 2))
    lexical_indices = list(range(1, S, 2))
    blank_post_per_frame = gamma[:, blank_indices].sum(axis=1)
    lexical_post_per_frame = gamma[:, lexical_indices].sum(axis=1)

    # Frame-level alignment state entropy (nats and normalized by log(S))
    clipped = np.clip(gamma, 1e-15, 1.0)
    frame_entropy = -(gamma * np.log(clipped)).sum(axis=1)
    mean_frame_entropy = float(frame_entropy.mean())
    norm_entropy = float(mean_frame_entropy / max(math.log(S), 1e-12))

    # 4. Viterbi forced alignment (exact MAP state path)
    vit = np.full((T, S), NEG_INF, dtype=np.float64)
    back = np.full((T, S), -1, dtype=np.int32)
    vit[0, 0] = lp[0, states[0]]
    if S > 1:
        vit[0, 1] = lp[0, states[1]]

    for t in range(1, T):
        for u in range(S):
            candidates = [(vit[t - 1, u], u)]
            if u >= 1:
                candidates.append((vit[t - 1, u - 1], u - 1))
            if u >= 2 and states[u] != blank_id and states[u] != states[u - 2]:
                candidates.append((vit[t - 1, u - 2], u - 2))
            best_prev_score, best_prev_u = max(candidates, key=lambda item: item[0])
            vit[t, u] = lp[t, states[u]] + best_prev_score
            back[t, u] = best_prev_u

    end_u = S - 1 if vit[T - 1, S - 1] >= vit[T - 1, S - 2] else S - 2
    viterbi_log_prob = float(vit[T - 1, end_u])
    path = [0] * T
    curr = end_u
    for t in range(T - 1, -1, -1):
        path[t] = int(curr)
        curr = int(back[t, curr]) if t > 0 else -1

    # Extract per-token alignment intervals & posterior stats
    token_alignments = []
    for k, tok_id in enumerate(target_ids):
        state_idx = 2 * k + 1
        vit_frames = [t for t, u in enumerate(path) if u == state_idx]
        if vit_frames:
            start_f = vit_frames[0]
            end_f = vit_frames[-1]
            duration = end_f - start_f + 1
        else:
            # Should not happen in valid forced path, guarded cleanly
            start_f = -1
            end_f = -1
            duration = 0

        post_vec = gamma[:, state_idx]
        post_sum = float(post_vec.sum())
        peak_f = int(np.argmax(post_vec))
        peak_post = float(post_vec[peak_f])
        # Normalized expected center-of-mass position in [0, 1]
        t_grid = np.arange(T, dtype=np.float64)
        com_frame = float((t_grid * post_vec).sum() / max(post_sum, 1e-12))
        com_norm = float(com_frame / max(T - 1, 1))
        vit_mid_norm = float((0.5 * (start_f + end_f)) / max(T - 1, 1)) if start_f >= 0 else -1.0

        # Per-token emission probability across Viterbi frames
        emit_probs = [math.exp(float(lp[t, tok_id])) for t in vit_frames] if vit_frames else [0.0]
        mean_emit_prob = float(np.mean(emit_probs))

        token_alignments.append({
            "token_position": k,
            "token_id": int(tok_id),
            "viterbi_start_frame": int(start_f),
            "viterbi_end_frame": int(end_f),
            "viterbi_duration": int(duration),
            "viterbi_mid_norm": round(vit_mid_norm, 4),
            "posterior_mass_sum": round(post_sum, 4),
            "posterior_peak_frame": int(peak_f),
            "posterior_peak_prob": round(peak_post, 4),
            "posterior_com_frame": round(com_frame, 4),
            "posterior_com_norm": round(com_norm, 4),
            "mean_viterbi_emit_prob": round(mean_emit_prob, 4),
        })

    return {
        "T": T,
        "L": L,
        "S": S,
        "states": states,
        "total_log_likelihood": float(total_log_lik),
        "normalized_log_likelihood": float(total_log_lik / max(L, 1)),
        "per_frame_log_likelihood": float(total_log_lik / max(T, 1)),
        "viterbi_log_prob": viterbi_log_prob,
        "gamma": gamma,
        "blank_posterior_per_frame": blank_post_per_frame,
        "lexical_posterior_per_frame": lexical_post_per_frame,
        "mean_blank_posterior": float(blank_post_per_frame.mean()),
        "mean_lexical_posterior": float(lexical_post_per_frame.mean()),
        "mean_alignment_entropy_nats": mean_frame_entropy,
        "normalized_alignment_entropy": norm_entropy,
        "viterbi_state_path": path,
        "viterbi_token_path": [states[u] for u in path],
        "token_alignments": token_alignments,
    }


def ctc_prefix_beam_search(
    log_probs: np.ndarray,
    beam_width: int = 10,
    blank_id: int = 0,
    prune_top_vocab: int = 50,
) -> Dict:
    """Exact log-space CTC prefix beam search without external language model.

    Tracks separate log-probabilities for paths ending in blank (pb) and ending
    in non-blank (pnb) per prefix tuple.
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    T, V = lp.shape
    beam: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, NEG_INF)}

    top_k_tokens = min(V, max(prune_top_vocab, beam_width + 5))

    for t in range(T):
        next_beam: Dict[Tuple[int, ...], List[float]] = defaultdict(lambda: [NEG_INF, NEG_INF])

        # Consider blank plus top-K highest-probability tokens at frame t
        frame_lp = lp[t]
        top_indices = np.argpartition(frame_lp, -top_k_tokens)[-top_k_tokens:]
        cand_tokens = set(int(x) for x in top_indices)
        cand_tokens.add(blank_id)

        for prefix, (p_b, p_nb) in beam.items():
            p_total = _logsumexp2(p_b, p_nb)

            # Transition 1: emit blank
            lp_blank = float(frame_lp[blank_id])
            next_beam[prefix][0] = _logsumexp2(next_beam[prefix][0], p_total + lp_blank)

            # Transition 2: emit non-blank token c
            last_tok = prefix[-1] if prefix else None
            for c in cand_tokens:
                if c == blank_id:
                    continue
                lp_c = float(frame_lp[c])
                if c == last_tok:
                    # Stay on same token (only from previous non-blank)
                    next_beam[prefix][1] = _logsumexp2(next_beam[prefix][1], p_nb + lp_c)
                    # Extend with repeated token ONLY via blank
                    new_prefix = prefix + (c,)
                    next_beam[new_prefix][1] = _logsumexp2(next_beam[new_prefix][1], p_b + lp_c)
                else:
                    new_prefix = prefix + (c,)
                    next_beam[new_prefix][1] = _logsumexp2(next_beam[new_prefix][1], p_total + lp_c)

        # Keep top beam_width prefixes by total log-probability
        scored = [
            (pref, (vals[0], vals[1]), _logsumexp2(vals[0], vals[1]))
            for pref, vals in next_beam.items()
        ]
        scored.sort(key=lambda item: item[2], reverse=True)
        beam = {pref: pair for pref, pair, _ in scored[:beam_width]}

    best_prefix, best_pair = max(beam.items(), key=lambda kv: _logsumexp2(kv[1][0], kv[1][1]))
    best_log_prob = _logsumexp2(best_pair[0], best_pair[1])
    return {
        "token_ids": list(best_prefix),
        "log_prob": float(best_log_prob),
        "prob": float(math.exp(best_log_prob)) if best_log_prob > -700.0 else 0.0,
    }


def assign_normalized_time_bin(t: int, T_out: int) -> str:
    """Assign frame index t in [0..T_out-1] to Section 4 normalized temporal bins."""
    if T_out <= 1:
        return "first_10"
    u = t / float(T_out - 1)
    if u < 0.10:
        return "first_10"
    if u < 0.25:
        return "10_to_25"
    if u <= 0.75:
        return "25_to_75"
    if u <= 0.90:
        return "75_to_90"
    return "final_10"


def stratify_length_bucket(T_out: int) -> str:
    """Stratify output length T_out into interpretability buckets."""
    if T_out <= 8:
        return "very_short_le8"
    if T_out <= 14:
        return "short_9_14"
    if T_out <= 22:
        return "medium_15_22"
    return "long_ge23"
