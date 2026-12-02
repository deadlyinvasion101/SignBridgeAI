"""SignBridge AI — Tests for Conversational ISL Translation Pilot Module."""

from pathlib import Path
import pytest
import torch

from SignBridgeAI.src.conversational import (
    ConversationalVocab,
    ConversationalPilotDataset,
    collate_conversational_pilot,
    PositionalEncoding,
    VisualToGlossCTCModel,
    Attention,
    GlossToEnglishSeq2Seq,
    TwoStageConversationalPipeline,
)

project_root = Path(__file__).resolve().parent.parent


def test_conversational_vocab():
    tokens = ["HELLO", "YOU", "HOW?", "CUTE"]
    vocab = ConversationalVocab(tokens)

    assert vocab.pad_id == 0
    assert vocab.sos_id == 1
    assert vocab.eos_id == 2
    assert vocab.unk_id == 3
    assert len(vocab) == 4 + 4  # 4 specials + 4 unique tokens

    encoded_with_special = vocab.encode("HELLO CUTE", add_special=True)
    assert encoded_with_special[0] == vocab.sos_id
    assert encoded_with_special[-1] == vocab.eos_id

    encoded_raw = vocab.encode("HELLO UNKNOWN_WORD", add_special=False)
    assert len(encoded_raw) == 2
    assert encoded_raw[1] == vocab.unk_id

    decoded = vocab.decode(encoded_with_special, remove_special=True)
    assert decoded == "HELLO CUTE"


def test_conversational_pilot_dataset_and_collate():
    manifest_path = project_root / "datasets" / "metadata" / "conversational_pilot_manifest.csv"
    assert manifest_path.exists()

    train_ds = ConversationalPilotDataset(manifest_path, split="train")
    test_ds = ConversationalPilotDataset(manifest_path, split="test", gloss_vocab=train_ds.gloss_vocab, text_vocab=train_ds.text_vocab)

    assert len(train_ds) > 0
    assert len(test_ds) > 0

    sample = train_ds[0]
    assert "features" in sample
    assert sample["features"].shape[-1] == 300
    assert "gloss_ids" in sample
    assert "text_ids" in sample
    assert sample["split"] == "train"

    # Test collation
    batch = collate_conversational_pilot([train_ds[0], train_ds[1]])
    assert batch["features"].shape[0] == 2
    assert batch["features"].shape[2] == 300
    assert batch["feature_mask"].shape == (2, batch["features"].shape[1])
    assert len(batch["lengths"]) == 2
    assert len(batch["sample_ids"]) == 2


def test_visual_to_gloss_ctc_model():
    vocab = ConversationalVocab(["HELLO", "YOU", "HOW?"])
    model = VisualToGlossCTCModel(
        input_dim=300,
        d_model=64,
        nhead=2,
        num_encoder_layers=1,
        dim_feedforward=128,
        vocab_size=len(vocab),
        blank_id=vocab.pad_id,
    )

    B, T = 2, 20
    features = torch.randn(B, T, 300)
    lengths = torch.tensor([20, 15], dtype=torch.long)
    mask = torch.ones((B, T), dtype=torch.bool)
    mask[1, 15:] = False

    log_probs, logits = model(features, lengths, mask)
    assert log_probs.shape == (T, B, len(vocab))
    assert logits.shape == (B, T, len(vocab))

    # Test loss computation
    targets = torch.tensor([[4, 5], [4, 0]], dtype=torch.long)
    target_lengths = torch.tensor([2, 1], dtype=torch.long)
    loss = model.compute_loss(log_probs, targets, lengths, target_lengths)
    assert not torch.isnan(loss)
    assert loss.item() > 0

    # Test greedy decoding
    preds = model.decode_greedy(logits, lengths, vocab)
    assert len(preds) == B
    assert isinstance(preds[0]["gloss"], str)
    assert "confidence" in preds[0]


def test_gloss_to_english_seq2seq():
    gloss_vocab = ConversationalVocab(["HELLO", "YOU", "HOW?"])
    english_vocab = ConversationalVocab(["hello", "how", "are", "you"])

    model = GlossToEnglishSeq2Seq(
        gloss_vocab_size=len(gloss_vocab),
        english_vocab_size=len(english_vocab),
        embed_dim=32,
        hidden_dim=64,
        attn_dim=32,
        pad_id=english_vocab.pad_id,
        sos_id=english_vocab.sos_id,
        eos_id=english_vocab.eos_id,
    )

    B, S = 2, 4
    gloss_ids = torch.tensor([[4, 5, 6, 0], [4, 5, 0, 0]], dtype=torch.long)
    target_ids = torch.tensor([[1, 4, 5, 6, 7, 2], [1, 4, 5, 2, 0, 0]], dtype=torch.long)
    gloss_mask = gloss_ids != 0

    logits = model(gloss_ids, target_ids, gloss_mask=gloss_mask, teacher_forcing_ratio=0.5)
    assert logits.shape == (B, target_ids.size(1), len(english_vocab))

    decoded = model.decode_greedy(gloss_ids, gloss_mask=gloss_mask, max_len=10, vocab=english_vocab)
    assert len(decoded) == B
    assert isinstance(decoded[0][0], str)


def test_two_stage_conversational_pipeline():
    gloss_vocab = ConversationalVocab(["HELLO", "YOU", "HOW?"])
    english_vocab = ConversationalVocab(["hello", "how", "are", "you"])

    stage_a = VisualToGlossCTCModel(
        input_dim=300,
        d_model=64,
        nhead=2,
        num_encoder_layers=1,
        dim_feedforward=128,
        vocab_size=len(gloss_vocab),
        blank_id=gloss_vocab.pad_id,
    )
    stage_b = GlossToEnglishSeq2Seq(
        gloss_vocab_size=len(gloss_vocab),
        english_vocab_size=len(english_vocab),
        embed_dim=32,
        hidden_dim=64,
        attn_dim=32,
        pad_id=english_vocab.pad_id,
        sos_id=english_vocab.sos_id,
        eos_id=english_vocab.eos_id,
    )
    pipeline = TwoStageConversationalPipeline(
        visual_model=stage_a,
        translation_model=stage_b,
        gloss_vocab=gloss_vocab,
        english_vocab=english_vocab,
    )

    B, T = 2, 25
    features = torch.randn(B, T, 300)
    lengths = torch.tensor([25, 18], dtype=torch.long)
    mask = torch.ones((B, T), dtype=torch.bool)
    mask[1, 18:] = False

    target_gloss = torch.tensor([[4, 5, 6], [4, 5, 0]], dtype=torch.long)
    target_gloss_lengths = torch.tensor([3, 2], dtype=torch.long)
    target_english = torch.tensor([[1, 4, 5, 6, 7, 2], [1, 4, 5, 2, 0, 0]], dtype=torch.long)

    out = pipeline(
        features=features,
        feature_lengths=lengths,
        feature_mask=mask,
        target_gloss_ids=target_gloss,
        target_gloss_lengths=target_gloss_lengths,
        target_english_ids=target_english,
    )

    assert "total_loss" in out
    assert "stage_a_loss" in out
    assert "stage_b_loss" in out
    assert not torch.isnan(out["total_loss"])

    # Test full end-to-end inference
    preds = pipeline.translate(features, lengths, mask)
    assert len(preds) == B
    assert "predicted_gloss" in preds[0]
    assert "predicted_english" in preds[0]
    assert "abstained" in preds[0]
    assert "confidence" in preds[0]


def test_confidence_abstention_and_compositionality():
    gloss_vocab = ConversationalVocab(["BABY", "CUTE", "SICK", "WATER", "COLD"])
    english_vocab = ConversationalVocab(["baby", "is", "cute", "sick", "water", "cold"])

    stage_a = VisualToGlossCTCModel(
        input_dim=300,
        d_model=64,
        nhead=2,
        num_encoder_layers=1,
        dim_feedforward=128,
        vocab_size=len(gloss_vocab),
        blank_id=gloss_vocab.pad_id,
    )
    stage_b = GlossToEnglishSeq2Seq(
        gloss_vocab_size=len(gloss_vocab),
        english_vocab_size=len(english_vocab),
        embed_dim=32,
        hidden_dim=64,
        attn_dim=32,
        pad_id=english_vocab.pad_id,
        sos_id=english_vocab.sos_id,
        eos_id=english_vocab.eos_id,
    )
    pipeline = TwoStageConversationalPipeline(
        visual_model=stage_a,
        translation_model=stage_b,
        gloss_vocab=gloss_vocab,
        english_vocab=english_vocab,
    )

    # 1. Test abstention with zero features and high confidence threshold
    zero_feats = torch.zeros(1, 10, 300)
    lengths = torch.tensor([10], dtype=torch.long)
    res = pipeline.translate(zero_feats, lengths, confidence_threshold=0.99)
    assert len(res) == 1
    assert res[0]["abstained"] is True
    assert "ABSTAIN" in res[0]["predicted_english"]

    # 2. Test Stage B compositionality on unseen gloss sequence
    unseen_gloss_ids = torch.tensor([[gloss_vocab.stoi["BABY"], gloss_vocab.stoi["SICK"]]], dtype=torch.long)
    decoded = stage_b.decode_greedy(unseen_gloss_ids, max_len=10, vocab=english_vocab)
    assert len(decoded) == 1
    assert isinstance(decoded[0][0], str)
