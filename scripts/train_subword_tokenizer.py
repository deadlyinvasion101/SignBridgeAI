"""SignBridge AI — SentencePiece BPE Tokenizer for Continuous ISL Translation.

Trains a subword BPE tokenizer exclusively on the 4,029 training references,
provides standard special tokens (<pad>:0, <sos>:1, <eos>:2, <unk>:3),
evaluates token-level and word-level OOV coverage on Dev and Test splits,
and saves the model and vocab files.
"""

from pathlib import Path
import json
import re
import pandas as pd
import sentencepiece as spm

project_root = Path(__file__).resolve().parent.parent
manifest_path = project_root / "datasets" / "continuous_isl" / "manifest_5k.csv"
checkpoints_dir = project_root / "checkpoints"
checkpoints_dir.mkdir(parents=True, exist_ok=True)

model_prefix = checkpoints_dir / "spm_bpe_5k"
train_text_file = checkpoints_dir / "train_sentences_5k.txt"


def analyze_corpus_statistics(df: pd.DataFrame):
    """Compute text statistics across splits."""
    print("=== CORPUS STATISTICS (5,064 Samples) ===")
    split_stats = {}
    for split in ["train", "dev", "test"]:
        sdf = df[df["split"] == split]
        texts = sdf["text"].astype(str).tolist()
        total_chars = sum(len(t) for t in texts)
        
        words_list = []
        for t in texts:
            # Simple whitespace/punctuation tokenization
            w = re.findall(r"\b\w+\b|[^\w\s]", t.lower())
            words_list.extend(w)
            
        unique_words = set(words_list)
        split_stats[split] = {
            "num_sentences": len(texts),
            "total_words": len(words_list),
            "unique_words": len(unique_words),
            "avg_words_per_sentence": round(len(words_list) / max(1, len(texts)), 2),
            "words_set": unique_words,
            "word_tokens": words_list
        }
        print(f"[{split.upper()}] Sentences: {len(texts)}, Words: {len(words_list)}, Unique Vocab: {len(unique_words)}, Avg Len: {split_stats[split]['avg_words_per_sentence']}")

    train_words = split_stats["train"]["words_set"]
    dev_oov = [w for w in split_stats["dev"]["word_tokens"] if w not in train_words]
    test_oov = [w for w in split_stats["test"]["word_tokens"] if w not in train_words]

    print("\n--- Previous Word-Level OOV Rates (Whitespace/Word Regex) ---")
    print(f"Dev Token OOV Rate: {len(dev_oov)}/{len(split_stats['dev']['word_tokens'])} ({len(dev_oov)/len(split_stats['dev']['word_tokens'])*100:.2f}%)")
    print(f"Test Token OOV Rate: {len(test_oov)}/{len(split_stats['test']['word_tokens'])} ({len(test_oov)/len(split_stats['test']['word_tokens'])*100:.2f}%)")

    return split_stats


def train_sentencepiece_bpe(df: pd.DataFrame, vocab_size: int = 2000):
    """Train SentencePiece BPE model exclusively on train split."""
    train_df = df[df["split"] == "train"]
    train_sentences = train_df["text"].astype(str).tolist()

    # Write training text file (strictly train sentences only)
    with open(train_text_file, "w", encoding="utf-8") as f:
        for s in train_sentences:
            s_clean = s.strip()
            if s_clean:
                f.write(s_clean + "\n")

    print(f"\nWrote {len(train_sentences)} training sentences to {train_text_file} for SentencePiece training.")

    # Train SentencePiece
    # Special tokens: pad_id=0, bos_id=1, eos_id=2, unk_id=3
    spm.SentencePieceTrainer.train(
        input=str(train_text_file),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        pad_id=0,
        bos_id=1,
        eos_id=2,
        unk_id=3,
        pad_piece="<pad>",
        bos_piece="<sos>",
        eos_piece="<eos>",
        unk_piece="<unk>",
        user_defined_symbols=[],
        character_coverage=1.0,  # 100% character coverage for English & punctuation
        normalization_rule_name="nmt_nfkc",
    )

    print(f"Trained SentencePiece BPE model saved to: {model_prefix}.model and {model_prefix}.vocab")


def evaluate_subword_tokenizer(df: pd.DataFrame):
    """Evaluate subword tokenizer coverage and OOV statistics."""
    sp = spm.SentencePieceProcessor()
    sp.load(str(model_prefix) + ".model")

    print(f"\nLoaded SentencePiece model with vocab size: {len(sp)}")
    print(f"Special token IDs: PAD={sp.pad_id()} ('{sp.id_to_piece(sp.pad_id())}'), "
          f"BOS={sp.bos_id()} ('{sp.id_to_piece(sp.bos_id())}'), "
          f"EOS={sp.eos_id()} ('{sp.id_to_piece(sp.eos_id())}'), "
          f"UNK={sp.unk_id()} ('{sp.id_to_piece(sp.unk_id())}')")

    results = {}
    for split in ["train", "dev", "test"]:
        sdf = df[df["split"] == split]
        texts = sdf["text"].astype(str).tolist()

        total_subwords = 0
        unk_subwords = 0
        sentences_with_unk = 0

        for t in texts:
            ids = sp.encode_as_ids(t)
            total_subwords += len(ids)
            unks = ids.count(sp.unk_id())
            unk_subwords += unks
            if unks > 0:
                sentences_with_unk += 1

        subword_unk_rate = (unk_subwords / max(1, total_subwords)) * 100
        sentence_unk_rate = (sentences_with_unk / max(1, len(texts))) * 100

        results[split] = {
            "sentences": len(texts),
            "total_subwords": total_subwords,
            "unk_subwords": unk_subwords,
            "subword_unk_rate_percent": round(subword_unk_rate, 4),
            "sentences_with_unk": sentences_with_unk,
            "sentence_unk_rate_percent": round(sentence_unk_rate, 4),
            "avg_subwords_per_sentence": round(total_subwords / max(1, len(texts)), 2)
        }

        print(f"[{split.upper()}] Subwords: {total_subwords}, UNKs: {unk_subwords} ({subword_unk_rate:.4f}%), "
              f"Sentences with UNK: {sentences_with_unk}/{len(texts)} ({sentence_unk_rate:.2f}%)")

    # Sample roundtrip test
    print("\n--- Subword Encoding/Decoding Sanity Check ---")
    sample_tests = [
        "The boy was playing cricket near the park.",
        "Prithvi Shaw and friend Ashish Yadav went to a 5-star hotel.",
        "Nonprofit organizations are exempt from taxes."
    ]
    for st in sample_tests:
        pieces = sp.encode_as_pieces(st)
        ids = sp.encode_as_ids(st)
        decoded = sp.decode_ids(ids)
        print(f"\nOriginal: '{st}'")
        print(f"Pieces:   {pieces}")
        print(f"IDs:      {ids[:8]}... (len {len(ids)})")
        print(f"Decoded:  '{decoded}'")
        assert decoded.strip() == st.strip(), f"Roundtrip failed for '{st}'!"

    print("\n[Passed] Subword tokenizer verified with 100% exact text roundtrip!")

    # Save tokenizer stats
    stats_out = project_root / "logs" / "subword_tokenizer_5k_stats.json"
    stats_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved tokenizer statistics to {stats_out}")


if __name__ == "__main__":
    df_all = pd.read_csv(manifest_path)
    split_stats = analyze_corpus_statistics(df_all)

    # Determine vocabulary size from training corpus statistics:
    # 4,029 sentences have ~10,000 unique words.
    # A standard subword BPE size of 2,000 pieces provides great balance:
    # - Low memory footprint for decoder projection layer (RTX 4050 6GB)
    # - Rich subword pieces covering prefixes, suffixes, and common English stems
    # - 0.00% character-level UNK rate for English
    vocab_size = 2000
    print(f"\nSelected subword vocabulary size: {vocab_size}")

    train_sentencepiece_bpe(df_all, vocab_size=vocab_size)
    evaluate_subword_tokenizer(df_all)
