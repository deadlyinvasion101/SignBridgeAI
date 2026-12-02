"""SignBridge AI — Phase 12.4 Build Conversational Parallel Corpus & Train Vocabularies.

Aligns ISL-CSLTR and ISLVT sentence partitions:
- All 101 ISL-CSLTR sentences are included in Train (since Signers 1-5 sign every sentence).
- ISLVT sentences are sentence-disjoint:
  - Val: s031, s035, s053, plus unextracted s032, s033, s034, s036, s054, s055, s056 (10 sentences)
  - Test: s018, s021, s075, s076, plus unextracted s077, s079, s080, s081, s023, s024 (10 sentences)
  - Train: remaining 58 ISLVT sentences.
- Multi-view co-grouping: frontal and side views share the same split.
- Generates train-fitted Gloss and English vocabularies with special tokens.
- Computes comprehensive OOV rates for Val and Test splits.
"""

import json
from pathlib import Path
import re
import pandas as pd

project_root = Path(__file__).resolve().parent.parent
meta_dir = project_root / 'datasets' / 'metadata'

# 1. Load ISL-CSLTR Sentences
csltr_meta_file = meta_dir / 'isl_csltr' / 'ISL Corpus sign glosses.csv'
df_csltr = pd.read_csv(csltr_meta_file)

csltr_pairs = []
for idx, r in df_csltr.iterrows():
    eng = " ".join(str(r.iloc[0]).strip().lower().split())
    gloss = " ".join(str(r.iloc[1]).strip().split())
    clean_id = re.sub(r'[^a-z0-9]+', '_', eng).strip('_')
    csltr_pairs.append({
        'sentence_id': f"csltr_{clean_id}",
        'source': 'isl_csltr',
        'english_sentence': eng,
        'isl_gloss': gloss,
        'marathi_sentence': "",
        'split': 'train',  # Signers 1-5 sign all sentences in train
    })

# 2. Load ISLVT Sentences
islvt_cat_file = meta_dir / 'islvt_master_catalog.csv'
df_islvt = pd.read_csv(islvt_cat_file)

val_srs = {31, 35, 53, 32, 33, 34, 36, 54, 55, 56}
test_srs = {18, 21, 75, 76, 77, 79, 80, 81, 23, 24}

islvt_pairs = []
for idx, r in df_islvt.iterrows():
    sr = int(r['sentence_id'])
    eng = " ".join(str(r['english_sentence']).strip().lower().split())
    gloss = " ".join(str(r['isl_gloss']).strip().split())
    marathi = str(r['marathi_sentence']).strip() if pd.notna(r['marathi_sentence']) else ""
    
    if sr in test_srs:
        split = 'test'
    elif sr in val_srs:
        split = 'val'
    else:
        split = 'train'
        
    islvt_pairs.append({
        'sentence_id': f"islvt_s{sr:03d}",
        'source': 'islvt',
        'english_sentence': eng,
        'isl_gloss': gloss,
        'marathi_sentence': marathi,
        'split': split,
    })

# Combine all sentence pairs
all_pairs = csltr_pairs + islvt_pairs
df_corpus = pd.DataFrame(all_pairs)
corpus_csv = meta_dir / 'conversational_parallel_corpus.csv'
df_corpus.to_csv(corpus_csv, index=False)
print(f"Saved complete parallel corpus ({len(df_corpus)} sentences) to {corpus_csv}")
print(f"Split distribution:\n{df_corpus['split'].value_counts().to_string()}")

# 3. Build Vocabularies strictly from Train Split
def tokenize_gloss(g):
    clean = re.sub(r'[^A-Za-z0-9 ]+', ' ', g.upper())
    return [t for t in clean.split() if t]

def tokenize_english(e):
    clean = re.sub(r'[^A-Za-z0-9 ]+', ' ', e.lower())
    return [t for t in clean.split() if t]

train_pairs = [p for p in all_pairs if p['split'] == 'train']
val_pairs = [p for p in all_pairs if p['split'] == 'val']
test_pairs = [p for p in all_pairs if p['split'] == 'test']

train_gloss_tokens = []
train_en_words = []

for p in train_pairs:
    train_gloss_tokens.extend(tokenize_gloss(p['isl_gloss']))
    train_en_words.extend(tokenize_english(p['english_sentence']))

unique_train_gloss = sorted(list(set(train_gloss_tokens)))
unique_train_en = sorted(list(set(train_en_words)))

specials = ['<PAD>', '<SOS>', '<EOS>', '<UNK>']
full_gloss_vocab = specials + unique_train_gloss
full_en_vocab = specials + unique_train_en

print(f"\n--- Train-Fitted Vocabularies ---")
print(f"Train Gloss Vocab Size: {len(full_gloss_vocab)} (4 specials + {len(unique_train_gloss)} lexical tokens)")
print(f"Train English Vocab Size: {len(full_en_vocab)} (4 specials + {len(unique_train_en)} lexical words)")

vocab_dir = meta_dir / 'vocabularies'
vocab_dir.mkdir(parents=True, exist_ok=True)

with open(vocab_dir / 'conversational_train_gloss_vocab.json', 'w', encoding='utf-8') as f:
    json.dump({
        'tokens': full_gloss_vocab,
        'itos': full_gloss_vocab,
        'stoi': {t: i for i, t in enumerate(full_gloss_vocab)},
        'token_to_id': {t: i for i, t in enumerate(full_gloss_vocab)},
    }, f, indent=2)

with open(vocab_dir / 'conversational_train_english_vocab.json', 'w', encoding='utf-8') as f:
    json.dump({
        'tokens': full_en_vocab,
        'itos': full_en_vocab,
        'stoi': {w: i for i, w in enumerate(full_en_vocab)},
        'token_to_id': {w: i for i, w in enumerate(full_en_vocab)},
    }, f, indent=2)

# 4. Compute OOV Rates
def calc_oov(pairs, gloss_vocab_set, en_vocab_set):
    g_tokens = [t for p in pairs for t in tokenize_gloss(p['isl_gloss'])]
    e_words = [w for p in pairs for w in tokenize_english(p['english_sentence'])]
    
    g_oov = [t for t in g_tokens if t not in gloss_vocab_set]
    e_oov = [w for w in e_words if w not in en_vocab_set]
    
    g_rate = (len(g_oov) / max(len(g_tokens), 1)) * 100
    e_rate = (len(e_oov) / max(len(e_words), 1)) * 100
    
    return {
        'total_gloss_tokens': len(g_tokens),
        'oov_gloss_count': len(g_oov),
        'oov_gloss_pct': round(g_rate, 2),
        'oov_gloss_unique': sorted(list(set(g_oov))),
        'total_english_words': len(e_words),
        'oov_english_count': len(e_oov),
        'oov_english_pct': round(e_rate, 2),
        'oov_english_unique': sorted(list(set(e_oov))),
    }

gloss_set = set(unique_train_gloss)
en_set = set(unique_train_en)

val_oov = calc_oov(val_pairs, gloss_set, en_set)
test_oov = calc_oov(test_pairs, gloss_set, en_set)

oov_report = {
    'train_sentences': len(train_pairs),
    'val_sentences': len(val_pairs),
    'test_sentences': len(test_pairs),
    'train_gloss_vocab_size': len(full_gloss_vocab),
    'train_english_vocab_size': len(full_en_vocab),
    'validation_oov': val_oov,
    'test_oov': test_oov,
}

with open(meta_dir / 'conversational_oov_audit.json', 'w', encoding='utf-8') as f:
    json.dump(oov_report, f, indent=2)

print("\n--- OOV Rates on Held-Out Sentence Splits ---")
print(f"Val Gloss OOV: {val_oov['oov_gloss_pct']}% ({val_oov['oov_gloss_count']}/{val_oov['total_gloss_tokens']} tokens)")
print(f"Val English OOV: {val_oov['oov_english_pct']}% ({val_oov['oov_english_count']}/{val_oov['total_english_words']} words)")
print(f"Test Gloss OOV: {test_oov['oov_gloss_pct']}% ({test_oov['oov_gloss_count']}/{test_oov['total_gloss_tokens']} tokens)")
print(f"Test English OOV: {test_oov['oov_english_pct']}% ({test_oov['oov_english_count']}/{test_oov['total_english_words']} words)")
