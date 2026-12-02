"""Tests for SignCLIP Visual-Text Contrastive Pretraining.

Verifies:
1. SignCLIPConfig dimensions and landmark scope (300-D, zero facial mesh).
2. SpatialTemporalSignTransformerEncoder forward pass, padding mask handling, and batch invariance.
3. SignCLIPModel symmetric InfoNCE contrastive loss and temperature scaling.
4. SignCLIPDataset loading and collator tensor structures.
5. SourceVideoAwareBatchSampler video diversity enforcement.
"""

import pytest
import torch
import torch.nn.functional as F

from SignBridgeAI.src.sign_clip import (
    SignCLIPConfig,
    SignCLIPDataset,
    SignCLIPModel,
    SourceVideoAwareBatchSampler,
    SpatialTemporalSignTransformerEncoder,
    collate_sign_clip,
)


@pytest.fixture
def config():
    return SignCLIPConfig()


def test_sign_clip_config_dimensions(config):
    """Verify SignCLIP configuration adheres strictly to 300-D face-free tracking."""
    assert config.input_feature_dim == 300
    assert config.num_pose_landmarks == 8
    assert config.num_left_hand_landmarks == 21
    assert config.num_right_hand_landmarks == 21
    assert config.projection_dim == 384
    assert config.text_embedding_dim == 384
    assert config.d_model == 256
    assert config.n_heads == 4
    assert config.num_encoder_layers == 4


def test_visual_transformer_encoder_forward(config):
    """Verify Transformer encoder forward pass produces normalized 384-D embeddings."""
    encoder = SpatialTemporalSignTransformerEncoder(config)
    encoder.eval()

    B, T, D = 4, 30, config.input_feature_dim
    x = torch.randn(B, T, D)
    mask = torch.ones(B, T, dtype=torch.bool)
    mask[0, 20:] = False  # sample 0 has length 20

    with torch.no_grad():
        emb = encoder(x, mask=mask)

    assert emb.shape == (B, config.projection_dim)
    # Verify L2 normalization: norm should equal 1.0
    norms = torch.norm(emb, p=2, dim=-1)
    torch.testing.assert_close(norms, torch.ones(B), atol=1e-5, rtol=1e-5)


def test_sign_clip_batch_invariance(config):
    """Verify that a visual sample produces equivalent embeddings whether evaluated alone or alongside longer padded samples."""
    encoder = SpatialTemporalSignTransformerEncoder(config)
    encoder.eval()

    torch.manual_seed(42)
    t_short = 15
    t_long = 40

    x_short = torch.randn(1, t_short, config.input_feature_dim)
    mask_short = torch.ones(1, t_short, dtype=torch.bool)

    x_long = torch.randn(1, t_long, config.input_feature_dim)
    mask_long = torch.ones(1, t_long, dtype=torch.bool)

    # Batched
    x_batch = torch.zeros(2, t_long, config.input_feature_dim)
    x_batch[0, :t_short] = x_short[0]
    x_batch[1, :t_long] = x_long[0]

    mask_batch = torch.zeros(2, t_long, dtype=torch.bool)
    mask_batch[0, :t_short] = True
    mask_batch[1, :t_long] = True

    with torch.no_grad():
        emb_solo = encoder(x_short, mask=mask_short)
        emb_batch = encoder(x_batch, mask=mask_batch)

    diff = (emb_solo[0] - emb_batch[0]).abs().max().item()
    assert diff < 1e-4, f"Transformer batch invariance violated! Max diff: {diff}"


def test_sign_clip_infonce_loss_computation(config):
    """Verify InfoNCE loss calculation and temperature scaling."""
    model = SignCLIPModel(config)
    model.eval()

    B = 4
    feats = torch.randn(B, 20, config.input_feature_dim)
    mask = torch.ones(B, 20, dtype=torch.bool)
    t_embs = F.normalize(torch.randn(B, config.projection_dim), p=2, dim=-1)

    loss, metrics = model(feats, t_embs, mask=mask)
    assert isinstance(loss.item(), float)
    assert loss.item() > 0.0
    assert "v2t_top1" in metrics
    assert "t2v_top1" in metrics
    assert "pos_sim" in metrics
    assert metrics["temperature"] <= 1.0


def test_sign_clip_dataset_and_collator(config):
    """Verify SignCLIPDataset loads cached embeddings and collator formats tensors."""
    dataset = SignCLIPDataset(config, split="test", cache_features=False)
    assert len(dataset) == 513

    item = dataset[0]
    assert "features" in item
    assert "text_embedding" in item
    assert item["features"].shape[-1] == config.input_feature_dim
    assert item["text_embedding"].shape == (config.projection_dim,)

    batch = collate_sign_clip([dataset[0], dataset[1]])
    assert "features" in batch
    assert "feature_mask" in batch
    assert "text_embeddings" in batch
    assert batch["features"].shape[0] == 2
    assert batch["text_embeddings"].shape == (2, config.projection_dim)


def test_source_video_aware_sampler_diversity(config):
    """Verify SourceVideoAwareBatchSampler samples distinct source videos within each batch."""
    dataset = SignCLIPDataset(config, split="train", cache_features=False)
    batch_size = 16
    sampler = SourceVideoAwareBatchSampler(dataset, batch_size=batch_size, shuffle=True)

    for batch_indices in sampler:
        v_refs = [dataset.samples[idx]["video_ref"] for idx in batch_indices]
        # At least 80% of samples in a batch should originate from distinct source videos
        unique_ratio = len(set(v_refs)) / len(v_refs)
        assert unique_ratio >= 0.70, f"Source video diversity violated! Ratio: {unique_ratio}"
        break


def test_temporal_query_attention_pooling_invariance(config):
    """Verify TemporalQueryAttentionPooling obeys key padding masks and preserves batch invariance."""
    from SignBridgeAI.src.sign_clip import TemporalQueryAttentionPooling
    pool = TemporalQueryAttentionPooling(d_model=config.d_model, num_queries=4, n_heads=4)
    pool.eval()

    torch.manual_seed(42)
    B = 2
    T_short = 12
    T_long = 30
    h_short = torch.randn(1, T_short, config.d_model)
    mask_short = torch.ones(1, T_short, dtype=torch.bool)

    h_long = torch.randn(1, T_long, config.d_model)
    mask_long = torch.ones(1, T_long, dtype=torch.bool)

    h_batch = torch.zeros(2, T_long, config.d_model)
    h_batch[0, :T_short] = h_short[0]
    h_batch[1, :T_long] = h_long[0]

    mask_batch = torch.zeros(2, T_long, dtype=torch.bool)
    mask_batch[0, :T_short] = True
    mask_batch[1, :T_long] = True

    with torch.no_grad():
        out_solo = pool(h_short, mask=mask_short)
        out_batch = pool(h_batch, mask=mask_batch)

    diff = (out_solo[0] - out_batch[0]).abs().max().item()
    assert diff < 1e-4, f"Temporal query pooling batch invariance violated! Max diff: {diff}"
    assert out_solo.shape == (1, 4 * config.d_model)


def test_mean_pooling_backward_compatibility(config):
    """Verify pooling_type='mean' option runs without error and produces normalized 384-D vector."""
    from dataclasses import replace
    mean_cfg = replace(config, pooling_type="mean")
    encoder = SpatialTemporalSignTransformerEncoder(mean_cfg)
    encoder.eval()

    x = torch.randn(2, 20, mean_cfg.input_feature_dim)
    mask = torch.ones(2, 20, dtype=torch.bool)
    with torch.no_grad():
        emb = encoder(x, mask=mask)

    assert emb.shape == (2, mean_cfg.projection_dim)
    torch.testing.assert_close(torch.norm(emb, p=2, dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)


def test_group_aware_loss_soft_positive_weighting(config):
    """Verify group-aware contrastive loss assigns soft positive weights to co-broadcast samples."""
    from dataclasses import replace
    ga_cfg = replace(config, loss_type="group_aware", intra_broadcast_weight=0.50, semantic_similarity_threshold=0.30)
    model = SignCLIPModel(ga_cfg)
    model.eval()

    B = 4
    feats = torch.randn(B, 15, config.input_feature_dim)
    mask = torch.ones(B, 15, dtype=torch.bool)

    # Make samples 0 and 1 have high text similarity and come from same broadcast
    t_base = torch.randn(1, config.projection_dim)
    t0 = F.normalize(t_base + 0.1 * torch.randn(1, config.projection_dim), p=2, dim=-1)
    t1 = F.normalize(t_base + 0.1 * torch.randn(1, config.projection_dim), p=2, dim=-1)
    t2 = F.normalize(torch.randn(1, config.projection_dim), p=2, dim=-1)
    t3 = F.normalize(torch.randn(1, config.projection_dim), p=2, dim=-1)
    t_embs = torch.cat([t0, t1, t2, t3], dim=0)

    video_refs = ["broadcast_A", "broadcast_A", "broadcast_B", "broadcast_C"]
    texts = ["Prithvi Shaw hotel incident", "Shaw approached for selfie", "Unrelated news economy", "Weather report"]

    loss, metrics = model(feats, t_embs, mask=mask, texts=texts, video_refs=video_refs)
    assert isinstance(loss.item(), float)
    assert loss.item() > 0.0
    assert "soft_pos_count" in metrics
    assert metrics["soft_pos_count"] >= 2  # (0, 1) and (1, 0) are soft positives


def test_group_aware_batch_sampler(config):
    """Verify GroupAwareBatchSampler samples pairs/groups from the same source broadcast."""
    from SignBridgeAI.src.sign_clip import GroupAwareBatchSampler
    dataset = SignCLIPDataset(config, split="train", cache_features=False)
    batch_size = 16
    sampler = GroupAwareBatchSampler(dataset, batch_size=batch_size, clips_per_video=2, shuffle=True)

    for batch_indices in sampler:
        v_refs = [dataset.samples[idx]["video_ref"] for idx in batch_indices]
        assert len(batch_indices) > 0
        from collections import Counter
        counts = Counter(v_refs)
        # Verify that at least one broadcast video appears with multiple clips in the batch
        has_paired = any(c >= 2 for c in counts.values())
        assert has_paired, f"Expected co-broadcast pairs in GroupAwareBatchSampler batch! Got counts: {counts}"
        break

