"""SignBridge AI — Phase 12.6 Conversational Stage A Baseline Training.

Architecture:
- 300-D input projection (8 upper-body pose + 42 hands x 3 spatial + 150 velocities)
- Temporal Conv1D subsampling (kernel=5, stride=2, padding=2)
- Positional encoding
- 2-layer Transformer encoder (d_model=128, nhead=4, dim_feedforward=256, dropout=0.1)
- Linear gloss classifier
- CTC loss with blank_id=0 (<BLANK>)

Training specifications:
- Training-only vocabulary fitting (strict held-out val/test)
- Validation-driven early stopping and checkpoint selection
- Fixed random seed (42)
- Checkpoint directory: checkpoints/experimental/conversational_stage_a/
- Evaluates: CTC loss, Token Error Rate (TER), Exact Match (EM), per-dataset, per-view, and per-signer breakdown.
"""

from collections import defaultdict
import json
import os
from pathlib import Path
import random
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root.parent))
sys.path.insert(0, str(project_root))

from src.conversational.models import VisualToGlossCTCModel

# ==============================================================================
# 1. Levenshtein Distance for Token Error Rate (TER)
# ==============================================================================
def levenshtein_tokens(ref: list, hyp: list):
    """Computes Levenshtein distance between two token lists."""
    R = len(ref)
    H = len(hyp)
    if R == 0:
        return H
    if H == 0:
        return R

    dp = np.zeros((R + 1, H + 1), dtype=int)
    for i in range(R + 1):
        dp[i, 0] = i
    for j in range(H + 1):
        dp[0, j] = j

    for i in range(1, R + 1):
        for j in range(1, H + 1):
            if ref[i - 1] == hyp[j - 1]:
                dp[i, j] = dp[i - 1, j - 1]
            else:
                dp[i, j] = 1 + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    return int(dp[R, H])

# ==============================================================================
# 2. Stage A Gloss Vocabulary (Training-Only Fitted)
# ==============================================================================
class StageAGlossVocab:
    def __init__(self, train_tokens: list):
        self.blank_token = "<BLANK>"  # CTC blank MUST be index 0
        self.pad_token = "<PAD>"      # index 1
        self.unk_token = "<UNK>"      # index 2
        self.specials = [self.blank_token, self.pad_token, self.unk_token]

        unique_lexical = sorted(list(set(train_tokens)))
        self.itos = self.specials + [t for t in unique_lexical if t not in self.specials]
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @property
    def blank_id(self) -> int:
        return 0

    @property
    def pad_id(self) -> int:
        return 1

    @property
    def unk_id(self) -> int:
        return 2

    @property
    def sos_id(self) -> int:
        return -1

    @property
    def eos_id(self) -> int:
        return -1

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, gloss_str: str) -> list:
        tokens = [tok.strip('.,?!:;\"\'').upper() for tok in gloss_str.split() if tok.strip('.,?!:;\"\'')]
        return [self.stoi.get(t, self.unk_id) for t in tokens]

    def decode(self, token_ids: list, remove_special: bool = True) -> str:
        words = []
        for idx in token_ids:
            if remove_special and idx in [self.blank_id, self.pad_id, self.unk_id]:
                continue
            if 0 <= idx < len(self.itos):
                words.append(self.itos[idx])
        return " ".join(words)

# ==============================================================================
# 3. Stage A Dataset & Collation
# ==============================================================================
class StageADataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, vocab: StageAGlossVocab):
        df = pd.read_csv(manifest_path)
        # Strictly filter for CTC valid samples in this split
        self.df = df[(df['split'] == split) & (df['is_ctc_valid'] == True)].reset_index(drop=True)
        self.vocab = vocab
        self.samples = self.df.to_dict('records')

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        row = self.samples[idx]
        feat_path = project_root / 'datasets' / row['feature_path']
        feats = np.load(feat_path).astype(np.float32)

        gloss_ids = self.vocab.encode(str(row['isl_gloss']))
        raw_tokens = [tok.strip('.,?!:;\"\'').upper() for tok in str(row['isl_gloss']).split() if tok.strip('.,?!:;\"\'')]

        return {
            'sample_id': row['sample_id'],
            'dataset_source': row['dataset_source'],
            'signer_id': row['signer_id'],
            'camera_view': row['camera_view'],
            'sentence_id': row['sentence_id'],
            'isl_gloss': str(row['isl_gloss']),
            'raw_tokens': raw_tokens,
            'features': torch.tensor(feats, dtype=torch.float32),
            'feature_length': feats.shape[0],
            'gloss_ids': torch.tensor(gloss_ids, dtype=torch.long),
            'gloss_length': len(gloss_ids),
            'split': row['split'],
        }

def collate_stage_a(batch: list) -> dict:
    B = len(batch)
    feat_tensors = [b['features'] for b in batch]
    feat_lens = torch.tensor([b['feature_length'] for b in batch], dtype=torch.long)
    max_T = max(feat_lens).item()

    padded_feats = torch.zeros((B, max_T, 300), dtype=torch.float32)
    feat_mask = torch.zeros((B, max_T), dtype=torch.bool)
    for i, f in enumerate(feat_tensors):
        padded_feats[i, :f.shape[0], :] = f
        feat_mask[i, :f.shape[0]] = True

    gloss_lens = torch.tensor([b['gloss_length'] for b in batch], dtype=torch.long)
    max_L = max(max(gloss_lens).item(), 1)
    padded_gloss = torch.zeros((B, max_L), dtype=torch.long)
    for i, b in enumerate(batch):
        g = b['gloss_ids']
        if len(g) > 0:
            padded_gloss[i, :len(g)] = g

    return {
        'features': padded_feats,
        'feature_lengths': feat_lens,
        'feature_mask': feat_mask,
        'gloss_ids': padded_gloss,
        'gloss_lengths': gloss_lens,
        'sample_ids': [b['sample_id'] for b in batch],
        'dataset_sources': [b['dataset_source'] for b in batch],
        'signer_ids': [b['signer_id'] for b in batch],
        'camera_views': [b['camera_view'] for b in batch],
        'sentence_ids': [b['sentence_id'] for b in batch],
        'isl_glosses': [b['isl_gloss'] for b in batch],
        'raw_tokens': [b['raw_tokens'] for b in batch],
    }

# ==============================================================================
# 4. Evaluation Function
# ==============================================================================
def evaluate_stage_a(model: VisualToGlossCTCModel, loader: DataLoader, vocab: StageAGlossVocab, device: torch.device):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    all_preds = []
    total_ref_tokens = 0
    total_edit_distance = 0
    exact_matches = 0

    group_metrics = defaultdict(lambda: {'ref_tokens': 0, 'edits': 0, 'exact': 0, 'count': 0})

    with torch.no_grad():
        for batch in loader:
            feats = batch['features'].to(device)
            f_lens = batch['feature_lengths'].to(device)
            mask = batch['feature_mask'].to(device)
            targets = batch['gloss_ids'].to(device)
            t_lens = batch['gloss_lengths'].to(device)

            log_probs, logits = model(feats, f_lens, mask)
            loss = model.compute_loss(log_probs, targets, f_lens, t_lens)
            B = feats.size(0)
            total_loss += loss.item() * B
            total_samples += B

            # Greedy decoding
            decoded_batch = model.decode_greedy(logits, f_lens, vocab)

            for b in range(B):
                pred_str = decoded_batch[b]['gloss']
                pred_tokens = pred_str.split()
                ref_tokens = batch['raw_tokens'][b]
                ref_str = " ".join(ref_tokens)

                ed = levenshtein_tokens(ref_tokens, pred_tokens)
                is_exact = (pred_tokens == ref_tokens)

                total_edit_distance += ed
                total_ref_tokens += len(ref_tokens)
                if is_exact:
                    exact_matches += 1

                # Group tracking
                source = batch['dataset_sources'][b]
                view = batch['camera_views'][b]
                signer = batch['signer_ids'][b]

                for grp in [f"source_{source}", f"view_{view}", f"signer_{signer}", f"source_view_{source}_{view}"]:
                    group_metrics[grp]['ref_tokens'] += len(ref_tokens)
                    group_metrics[grp]['edits'] += ed
                    group_metrics[grp]['count'] += 1
                    if is_exact:
                        group_metrics[grp]['exact'] += 1

                all_preds.append({
                    'sample_id': batch['sample_ids'][b],
                    'dataset_source': source,
                    'signer_id': signer,
                    'camera_view': view,
                    'ref_gloss': ref_str,
                    'pred_gloss': pred_str,
                    'confidence': decoded_batch[b]['confidence'],
                    'abstained': decoded_batch[b]['abstained'],
                    'edit_distance': ed,
                    'ref_length': len(ref_tokens),
                    'exact_match': is_exact,
                })

    mean_loss = total_loss / max(total_samples, 1)
    ter = (total_edit_distance / max(total_ref_tokens, 1)) * 100.0
    em = (exact_matches / max(total_samples, 1)) * 100.0

    group_results = {}
    for grp, m in group_metrics.items():
        g_ter = (m['edits'] / max(m['ref_tokens'], 1)) * 100.0
        g_em = (m['exact'] / max(m['count'], 1)) * 100.0
        group_results[grp] = {
            'count': m['count'],
            'ter': round(g_ter, 2),
            'exact_match': round(g_em, 2),
        }

    return {
        'loss': round(mean_loss, 4),
        'ter': round(ter, 2),
        'exact_match': round(em, 2),
        'total_samples': total_samples,
        'group_metrics': group_results,
        'predictions': all_preds,
    }

# ==============================================================================
# 5. Training Pipeline
# ==============================================================================
def train_stage_a():
    print("=" * 75)
    print("SignBridge AI — Phase 12.6 Conversational Stage A Baseline Training")
    print("=" * 75)

    # 1. Reproducibility
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 2. Output Directories
    ckpt_dir = project_root / 'checkpoints' / 'experimental' / 'conversational_stage_a'
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = project_root / 'logs'
    logs_dir.mkdir(parents=True, exist_ok=True)

    manifest_p = project_root / 'datasets' / 'metadata' / 'conversational_manifest.csv'
    df_manifest = pd.read_csv(manifest_p)

    # 3. Fit Vocabulary STRICTLY on Train Split
    train_valid_df = df_manifest[(df_manifest['split'] == 'train') & (df_manifest['is_ctc_valid'] == True)]
    print(f"Fitting vocabulary strictly on {len(train_valid_df)} training samples...")

    train_tokens = []
    for g in train_valid_df['isl_gloss'].dropna():
        tokens = [tok.strip('.,?!:;\"\'').upper() for tok in str(g).split() if tok.strip('.,?!:;\"\'')]
        train_tokens.extend(tokens)

    vocab = StageAGlossVocab(train_tokens)
    print(f"Fitted Stage A Gloss Vocab: {len(vocab)} tokens (3 specials: <BLANK>=0, <PAD>=1, <UNK>=2 + {len(vocab)-3} lexical)")

    # Save vocab
    with open(ckpt_dir / 'stage_a_gloss_vocab.json', 'w', encoding='utf-8') as f:
        json.dump({'tokens': vocab.itos, 'stoi': vocab.stoi}, f, indent=2)

    # 4. Prepare Datasets & Loaders
    ds_train = StageADataset(manifest_p, 'train', vocab)
    ds_val = StageADataset(manifest_p, 'val', vocab)
    ds_test = StageADataset(manifest_p, 'test', vocab)

    print(f"Dataset partition sizes (CTC valid):")
    print(f"  Train: {len(ds_train)} samples")
    print(f"  Val:   {len(ds_val)} samples (Signer 6 held-out volunteer + ISLVT held-out sentences)")
    print(f"  Test:  {len(ds_test)} samples (Signer 7 held-out native deaf + ISLVT held-out sentences)")

    batch_size = 16
    loader_train = DataLoader(ds_train, batch_size=batch_size, shuffle=True, collate_fn=collate_stage_a)
    loader_val = DataLoader(ds_val, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a)
    loader_test = DataLoader(ds_test, batch_size=batch_size, shuffle=False, collate_fn=collate_stage_a)

    # 5. Initialize Model
    # Architecture: 300-D proj -> Conv1D (k=5, s=2, p=2) -> PosEnc -> 2-layer Transformer (d=128, ff=256) -> Classifier
    model = VisualToGlossCTCModel(
        input_dim=300,
        d_model=128,
        nhead=4,
        num_encoder_layers=2,
        dim_feedforward=256,
        dropout=0.1,
        vocab_size=len(vocab),
        blank_id=vocab.blank_id,
        use_conv1d=True,
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel Architecture: Conv1D + 2-layer Transformer Encoder (d=128, nhead=4, ff=256)")
    print(f"Total Trainable Parameters: {total_params:,}")

    # Save Model Config
    config = {
        'input_dim': 300,
        'd_model': 128,
        'nhead': 4,
        'num_encoder_layers': 2,
        'dim_feedforward': 256,
        'dropout': 0.1,
        'vocab_size': len(vocab),
        'blank_id': 0,
        'use_conv1d': True,
        'conv1d_kernel': 5,
        'conv1d_stride': 2,
        'conv1d_padding': 2,
        'seed': seed,
        'batch_size': batch_size,
        'learning_rate': 1e-3,
        'weight_decay': 1e-4,
        'train_samples': len(ds_train),
        'val_samples': len(ds_val),
        'test_samples': len(ds_test),
    }
    with open(ckpt_dir / 'model_config.json', 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=2)

    # 6. Optimizer, Scheduler & Training Loop
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 35
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_loss = float('inf')
    best_val_ter = float('inf')
    best_epoch = 0
    patience = 12
    patience_counter = 0

    history = []

    print("\n--- Starting Controlled Training Loop ---")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_batches = 0

        for batch in loader_train:
            feats = batch['features'].to(device)
            f_lens = batch['feature_lengths'].to(device)
            mask = batch['feature_mask'].to(device)
            targets = batch['gloss_ids'].to(device)
            t_lens = batch['gloss_lengths'].to(device)

            optimizer.zero_grad()
            log_probs, logits = model(feats, f_lens, mask)
            loss = model.compute_loss(log_probs, targets, f_lens, t_lens)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            train_batches += 1

        scheduler.step()
        avg_train_loss = train_loss / max(train_batches, 1)

        # Validation Evaluation
        val_eval = evaluate_stage_a(model, loader_val, vocab, device)
        val_loss = val_eval['loss']
        val_ter = val_eval['ter']
        val_em = val_eval['exact_match']

        history.append({
            'epoch': epoch,
            'train_loss': round(avg_train_loss, 4),
            'val_loss': round(val_loss, 4),
            'val_ter': val_ter,
            'val_exact_match': val_em,
            'lr': round(optimizer.param_groups[0]['lr'], 6),
        })

        improved = False
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_ter = val_ter
            best_epoch = epoch
            patience_counter = 0
            improved = True
            # Save best checkpoint
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_ter': val_ter,
                'config': config,
            }, ckpt_dir / 'stage_a_best.pt')
        else:
            patience_counter += 1

        mark = "*" if improved else " "
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f} | Val TER: {val_ter:.1f}% | Val EM: {val_em:.1f}% {mark}")

        if patience_counter >= patience:
            print(f"Early stopping triggered at epoch {epoch} (no val loss improvement for {patience} epochs).")
            break

    # Save training history
    df_hist = pd.DataFrame(history)
    df_hist.to_csv(logs_dir / 'stage_a_training_history.csv', index=False)

    print(f"\nTraining Complete. Best Checkpoint at Epoch {best_epoch}: Val Loss = {best_val_loss:.4f}, Val TER = {best_val_ter:.1f}%")

    # 7. Final Comprehensive Evaluation across Train, Val, and Test
    print("\n--- Final Multi-Split Evaluation using Best Checkpoint ---")
    best_ckpt = torch.load(ckpt_dir / 'stage_a_best.pt', map_location=device)
    model.load_state_dict(best_ckpt['model_state_dict'])

    train_eval = evaluate_stage_a(model, loader_train, vocab, device)
    val_eval = evaluate_stage_a(model, loader_val, vocab, device)
    test_eval = evaluate_stage_a(model, loader_test, vocab, device)

    eval_summary = {
        'best_epoch': best_epoch,
        'best_checkpoint_path': str(ckpt_dir / 'stage_a_best.pt'),
        'train_metrics': {'loss': train_eval['loss'], 'ter': train_eval['ter'], 'exact_match': train_eval['exact_match'], 'samples': train_eval['total_samples'], 'groups': train_eval['group_metrics']},
        'val_metrics': {'loss': val_eval['loss'], 'ter': val_eval['ter'], 'exact_match': val_eval['exact_match'], 'samples': val_eval['total_samples'], 'groups': val_eval['group_metrics']},
        'test_metrics': {'loss': test_eval['loss'], 'ter': test_eval['ter'], 'exact_match': test_eval['exact_match'], 'samples': test_eval['total_samples'], 'groups': test_eval['group_metrics']},
    }

    with open(logs_dir / 'stage_a_evaluation_results.json', 'w', encoding='utf-8') as f:
        json.dump(eval_summary, f, indent=2)

    # Save Qualitative Prediction Tables
    qual_records = []
    for split_name, ev in [('train', train_eval), ('val', val_eval), ('test', test_eval)]:
        for p in ev['predictions']:
            qual_records.append({'split': split_name, **p})
    df_qual = pd.DataFrame(qual_records)
    df_qual.to_csv(logs_dir / 'stage_a_qualitative_predictions.csv', index=False)

    print("\n=== SUMMARY OF RESULTS ===")
    print(f"TRAIN: Loss = {train_eval['loss']:.4f} | TER = {train_eval['ter']:.1f}% | EM = {train_eval['exact_match']:.1f}% ({train_eval['total_samples']} samples)")
    print(f"VAL:   Loss = {val_eval['loss']:.4f} | TER = {val_eval['ter']:.1f}% | EM = {val_eval['exact_match']:.1f}% ({val_eval['total_samples']} samples)")
    print(f"TEST:  Loss = {test_eval['loss']:.4f} | TER = {test_eval['ter']:.1f}% | EM = {test_eval['exact_match']:.1f}% ({test_eval['total_samples']} samples)")

    print("\nPer-Group TER Breakdown:")
    print("Validation Groups:")
    for grp, m in val_eval['group_metrics'].items():
        print(f"  {grp:35s}: TER = {m['ter']:5.1f}% | EM = {m['exact_match']:4.1f}% ({m['count']} samples)")
    print("Test Groups:")
    for grp, m in test_eval['group_metrics'].items():
        print(f"  {grp:35s}: TER = {m['ter']:5.1f}% | EM = {m['exact_match']:4.1f}% ({m['count']} samples)")

    return eval_summary

if __name__ == '__main__':
    train_stage_a()
