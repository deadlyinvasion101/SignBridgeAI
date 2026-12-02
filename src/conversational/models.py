"""SignBridge AI — Two-Stage Conversational ISL Translation Models.

Stage A: Visual Pose (300-D) -> Continuous ISL Gloss Sequence (CTC)
Stage B: ISL Gloss Sequence -> Meaningful English Sentence (Seq2Seq Translation)
"""

from typing import Dict, List, Optional, Tuple, Union
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dataset import ConversationalVocab


def compute_conv1d_output_lengths(
    input_lengths: torch.Tensor,
    kernel_size: int = 5,
    stride: int = 2,
    padding: int = 2,
    dilation: int = 1,
) -> torch.Tensor:
    """Compute exact 1D convolution output length using PyTorch's floor formula.

    L_out = floor((L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
    """
    numerator = input_lengths + (2 * padding) - (dilation * (kernel_size - 1)) - 1
    out_lengths = torch.div(numerator, stride, rounding_mode="floor") + 1
    return torch.clamp(out_lengths, min=1)


class MaskedBiGRUCTCModel(nn.Module):
    """Repaired Stage A architecture: Offline Masked Conv1D + 2-Layer BiGRU + CTC.

    Note: This is an offline segmented-sequence architecture (symmetric Conv1D with
    padding=2 plus bidirectional GRU), not a causal streaming model.
    """

    def __init__(
        self,
        input_dim: int = 300,
        d_model: int = 128,
        conv_kernel_size: int = 5,
        conv_stride: int = 2,
        conv_padding: int = 2,
        conv_dilation: int = 1,
        gru_hidden_size: int = 128,
        gru_num_layers: int = 2,
        dropout: float = 0.2,
        vocab_size: int = 280,
        blank_id: int = 0,
        zero_infinity: bool = False,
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
        self.vocab_size = vocab_size
        self.blank_id = blank_id

        # 1-2. Framewise projection + per-timestep LayerNorm
        self.input_linear = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)

        # 4-7. Temporal Conv1D subsampling + per-timestep LayerNorm (no BatchNorm1d)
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

        # 9. Packed Bidirectional GRU encoder
        self.gru = nn.GRU(
            input_size=d_model,
            hidden_size=gru_hidden_size,
            num_layers=gru_num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if gru_num_layers > 1 else 0.0,
        )

        # 10-11. Linear classifier + CTC loss
        self.classifier = nn.Linear(gru_hidden_size * 2, vocab_size)
        self.ctc_loss_fn = nn.CTCLoss(
            blank=blank_id,
            reduction="mean",
            zero_infinity=zero_infinity,
        )

    @staticmethod
    def build_length_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        """Create [B, max_len] boolean mask (True for valid timesteps)."""
        positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return positions < lengths.unsqueeze(1)

    def get_subsampled_lengths(self, feature_lengths: torch.Tensor) -> torch.Tensor:
        """Calculate exact temporal lengths after Conv1D subsampling."""
        return compute_conv1d_output_lengths(
            feature_lengths,
            kernel_size=self.conv_kernel_size,
            stride=self.conv_stride,
            padding=self.conv_padding,
            dilation=self.conv_dilation,
        )

    def project_and_mask(
        self, features: torch.Tensor, feature_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project [B, T, 300] -> [B, T, d_model], apply LayerNorm, zero-mask padding."""
        in_mask = self.build_length_mask(feature_lengths, features.size(1))
        h = self.input_linear(features)
        h = self.input_norm(h)
        h = h.masked_fill(~in_mask.unsqueeze(-1), 0.0)
        return h, in_mask

    def conv_subsample_and_mask(
        self, projected: torch.Tensor, feature_lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply Conv1D, transpose to [B, T_out, C], apply LayerNorm/ReLU/Dropout, zero-mask."""
        h_conv = self.conv1d(projected.transpose(1, 2)).transpose(1, 2)  # [B, T_out, d_model]
        sub_lengths = self.get_subsampled_lengths(feature_lengths)
        out_mask = self.build_length_mask(sub_lengths, h_conv.size(1))
        h_conv = self.conv_norm(h_conv)
        h_conv = self.conv_act(h_conv)
        h_conv = self.temporal_dropout(h_conv)
        h_conv = h_conv.masked_fill(~out_mask.unsqueeze(-1), 0.0)
        return h_conv, sub_lengths, out_mask

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        feature_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with strict padding isolation.

        Args:
            features: [B, T, input_dim]
            feature_lengths: [B] true unpadded input lengths
            feature_mask: Optional [B, T] boolean mask (unused in favor of exact lengths,
                validated when provided if shapes match).

        Returns:
            log_probs: [T_out, B, vocab_size]
            logits: [B, T_out, vocab_size]
        """
        h_proj, in_mask = self.project_and_mask(features, feature_lengths)
        if feature_mask is not None and feature_mask.shape == in_mask.shape:
            # Guard against silent mask/length mismatches
            if not torch.equal(feature_mask.bool().to(in_mask.device), in_mask):
                raise ValueError("feature_mask does not match feature_lengths")

        h_conv, sub_lengths, out_mask = self.conv_subsample_and_mask(h_proj, feature_lengths)
        T_out = h_conv.size(1)

        # Pack valid lengths so backward GRU states never touch padded frames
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

        logits = self.classifier(gru_out)  # [B, T_out, vocab_size]
        logits = logits.masked_fill(~out_mask.unsqueeze(-1), 0.0)
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # [T_out, B, vocab_size]
        return log_probs, logits

    def compute_loss(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss using exact valid subsampled lengths and target lengths."""
        eff_lengths = self.get_subsampled_lengths(input_lengths)
        return self.ctc_loss_fn(log_probs, targets, eff_lengths, target_lengths)

    @torch.no_grad()
    def decode_greedy(
        self,
        logits: torch.Tensor,
        feature_lengths: torch.Tensor,
        vocab: ConversationalVocab,
        confidence_threshold: float = 0.35,
    ) -> List[Dict]:
        """Greedy CTC decoding with blank collapse and per-token softmax confidence."""
        B = logits.size(0)
        probs = F.softmax(logits, dim=-1)
        best_tokens = torch.argmax(logits, dim=-1)
        eff_lengths = self.get_subsampled_lengths(feature_lengths)
        predictions = []

        pad_id = getattr(vocab, "pad_id", -1)
        unk_id = getattr(vocab, "unk_id", -1)
        sos_id = getattr(vocab, "sos_id", -1)
        eos_id = getattr(vocab, "eos_id", -1)

        for b in range(B):
            valid_len = int(eff_lengths[b].item())
            seq = best_tokens[b, :valid_len].tolist()

            collapsed = []
            token_confs = []
            emission_frames = []
            prev = None
            for t_idx, token in enumerate(seq):
                if token != prev:
                    if (
                        token != self.blank_id
                        and token != pad_id
                        and token != unk_id
                        and token != sos_id
                        and token != eos_id
                    ):
                        collapsed.append(token)
                        token_confs.append(float(probs[b, t_idx, token].item()))
                        emission_frames.append(t_idx)
                    prev = token

            mean_conf = float(sum(token_confs) / len(token_confs)) if token_confs else 0.0
            gloss_str = vocab.decode(collapsed, remove_special=True) if collapsed else ""
            abstained = (len(collapsed) == 0) or (mean_conf < confidence_threshold)

            predictions.append({
                "gloss": gloss_str,
                "token_ids": collapsed,
                "emission_frames": emission_frames,
                "confidence": round(mean_conf, 4),
                "abstained": abstained,
                "valid_out_len": valid_len,
                "argmax_ids": seq,
            })

        return predictions


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, d_model: int, max_len: int = 2000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_model]
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class VisualToGlossCTCModel(nn.Module):
    """Stage A: Continuous Visual Pose (300-D) to ISL Gloss Sequence via CTC."""

    def __init__(
        self,
        input_dim: int = 300,
        d_model: int = 128,
        nhead: int = 4,
        num_encoder_layers: int = 2,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        vocab_size: int = 50,
        blank_id: int = 0,
        use_conv1d: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.d_model = d_model
        self.blank_id = blank_id
        self.vocab_size = vocab_size
        self.use_conv1d = use_conv1d

        # Linear projection of 300-D landmarks + velocities
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
        )

        # Optional Temporal Conv1D subsampling (kernel=5, stride=2, padding=2)
        if self.use_conv1d:
            self.conv1d = nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2),
                nn.BatchNorm1d(d_model),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
        else:
            self.conv1d = None

        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            enable_nested_tensor=False,
        )

        # Classifier head to gloss vocabulary
        self.classifier = nn.Linear(d_model, vocab_size)

        # CTC Loss criterion
        self.ctc_loss_fn = nn.CTCLoss(
            blank=blank_id,
            reduction="mean",
            zero_infinity=True,
        )

    def get_subsampled_lengths(self, feature_lengths: torch.Tensor) -> torch.Tensor:
        """Calculate effective temporal length after Conv1D subsampling (k=5, s=2, p=2)."""
        if not self.use_conv1d:
            return feature_lengths
        # T_out = floor((T + 4 - 4 - 1)/2) + 1 = floor((T-1)/2) + 1 = ceil(T/2)
        return torch.clamp((feature_lengths + 1) // 2, min=1)

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        feature_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass.
        
        Args:
            features: [B, T, 300]
            feature_lengths: [B]
            feature_mask: [B, T] boolean mask (True for valid frames)
            
        Returns:
            log_probs: [T_out, B, vocab_size] for CTC loss
            logits: [B, T_out, vocab_size]
        """
        # Linear projection
        h = self.input_proj(features)  # [B, T, d_model]

        # Conv1D temporal subsampling
        if self.use_conv1d and self.conv1d is not None:
            # Conv1d expects [B, d_model, T]
            h = self.conv1d(h.transpose(1, 2)).transpose(1, 2)  # [B, T_out, d_model]
            sub_lengths = self.get_subsampled_lengths(feature_lengths)
            B, T_out, _ = h.shape
            device = features.device
            padding_mask = torch.arange(T_out, device=device).unsqueeze(0) >= sub_lengths.unsqueeze(1)
        else:
            if feature_mask is not None:
                padding_mask = ~feature_mask
            else:
                B, T, _ = features.shape
                device = features.device
                padding_mask = torch.arange(T, device=device).unsqueeze(0) >= feature_lengths.unsqueeze(1)

        h = self.pos_encoder(h)
        encoded = self.transformer_encoder(h, src_key_padding_mask=padding_mask)  # [B, T_out, d_model]
        logits = self.classifier(encoded)  # [B, T_out, vocab_size]
        log_probs = F.log_softmax(logits, dim=-1).transpose(0, 1)  # [T_out, B, vocab_size]

        return log_probs, logits

    def compute_loss(
        self,
        log_probs: torch.Tensor,
        targets: torch.Tensor,
        input_lengths: torch.Tensor,
        target_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Compute CTC loss.
        
        targets: [B, L_target] (contains target gloss token IDs without blanks/pads)
        """
        eff_lengths = self.get_subsampled_lengths(input_lengths)
        return self.ctc_loss_fn(log_probs, targets, eff_lengths, target_lengths)

    @torch.no_grad()
    def decode_greedy(
        self,
        logits: torch.Tensor,
        feature_lengths: torch.Tensor,
        vocab: ConversationalVocab,
        confidence_threshold: float = 0.35,
    ) -> List[Dict]:
        """Greedy CTC decoding with confidence estimation and blank collapse."""
        B, T, _ = logits.shape
        probs = F.softmax(logits, dim=-1)
        best_tokens = torch.argmax(logits, dim=-1)  # [B, T]
        predictions = []

        eff_lengths = self.get_subsampled_lengths(feature_lengths)

        for b in range(B):
            valid_len = int(eff_lengths[b].item())
            seq = best_tokens[b, :valid_len].tolist()

            # CTC collapse: remove consecutive repeats and blanks
            collapsed = []
            token_confs = []
            prev = None
            sos_id = getattr(vocab, "sos_id", -1)
            eos_id = getattr(vocab, "eos_id", -1)
            pad_id = getattr(vocab, "pad_id", -1)
            unk_id = getattr(vocab, "unk_id", -1)

            for t_idx, token in enumerate(seq):
                if token != prev:
                    if token != self.blank_id and token != pad_id and token != unk_id:
                        if token != sos_id and token != eos_id:
                            collapsed.append(token)
                            token_confs.append(float(probs[b, t_idx, token].item()))
                    prev = token

            if len(token_confs) > 0:
                mean_conf = float(sum(token_confs) / len(token_confs))
            else:
                mean_conf = 0.0

            abstained = (len(collapsed) == 0) or (mean_conf < confidence_threshold)
            gloss_str = vocab.decode(collapsed, remove_special=True) if len(collapsed) > 0 else ""

            predictions.append({
                "gloss": gloss_str,
                "token_ids": collapsed,
                "confidence": round(mean_conf, 4),
                "abstained": abstained,
            })

        return predictions


class Attention(nn.Module):
    """Bahdanau additive attention."""

    def __init__(self, enc_dim: int, dec_dim: int, attn_dim: int):
        super().__init__()
        self.enc_proj = nn.Linear(enc_dim, attn_dim, bias=False)
        self.dec_proj = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        decoder_state: torch.Tensor,
        encoder_outputs: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # decoder_state: [B, dec_dim]
        # encoder_outputs: [B, S, enc_dim]
        # mask: [B, S] True for valid tokens
        src_len = encoder_outputs.size(1)

        dec_proj = self.dec_proj(decoder_state).unsqueeze(1).expand(-1, src_len, -1)  # [B, S, attn_dim]
        enc_proj = self.enc_proj(encoder_outputs)  # [B, S, attn_dim]

        energy = torch.tanh(enc_proj + dec_proj)  # [B, S, attn_dim]
        scores = self.v(energy).squeeze(-1)  # [B, S]

        if mask is not None:
            scores = scores.masked_fill(~mask, -1e9)

        return F.softmax(scores, dim=-1)  # [B, S]


class GlossToEnglishSeq2Seq(nn.Module):
    """Stage B: ISL Gloss Sequence to English Sentence Translation Model."""

    def __init__(
        self,
        gloss_vocab_size: int,
        english_vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 256,
        attn_dim: int = 128,
        dropout: float = 0.1,
        pad_id: int = 0,
        sos_id: int = 1,
        eos_id: int = 2,
    ):
        super().__init__()
        self.gloss_vocab_size = gloss_vocab_size
        self.english_vocab_size = english_vocab_size
        self.hidden_dim = hidden_dim
        self.pad_id = pad_id
        self.sos_id = sos_id
        self.eos_id = eos_id

        # Gloss Encoder
        self.gloss_embed = nn.Embedding(gloss_vocab_size, embed_dim, padding_idx=pad_id)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.GRU(
            embed_dim,
            hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )

        # English Decoder
        self.english_embed = nn.Embedding(english_vocab_size, embed_dim, padding_idx=pad_id)
        self.attention = Attention(enc_dim=hidden_dim, dec_dim=hidden_dim, attn_dim=attn_dim)
        self.decoder_cell = nn.GRUCell(embed_dim + hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim * 2, english_vocab_size)

    def encode(
        self,
        gloss_ids: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # gloss_ids: [B, S]
        emb = self.dropout(self.gloss_embed(gloss_ids))
        enc_outputs, hidden = self.encoder(emb)  # enc_outputs: [B, S, hidden_dim]
        # Concat bidirectional hidden states for decoder init: [B, hidden_dim]
        h_forward, h_backward = hidden[0], hidden[1]
        dec_hidden = torch.cat([h_forward, h_backward], dim=1)
        return enc_outputs, dec_hidden

    def forward(
        self,
        gloss_ids: torch.Tensor,
        target_ids: torch.Tensor,
        gloss_mask: Optional[torch.Tensor] = None,
        teacher_forcing_ratio: float = 0.5,
    ) -> torch.Tensor:
        """Forward pass with teacher forcing.
        
        gloss_ids: [B, S]
        target_ids: [B, T_tgt] (starts with SOS, ends with EOS)
        """
        B, T_tgt = target_ids.shape
        enc_outputs, dec_state = self.encode(gloss_ids, gloss_mask)

        outputs = torch.zeros(B, T_tgt, self.english_vocab_size, device=target_ids.device)

        input_token = target_ids[:, 0]  # SOS

        for t in range(1, T_tgt):
            emb = self.dropout(self.english_embed(input_token))  # [B, embed_dim]

            # Compute attention over encoder outputs
            attn_weights = self.attention(dec_state, enc_outputs, gloss_mask)  # [B, S]
            context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)  # [B, hidden_dim]

            # Update decoder state
            cell_input = torch.cat([emb, context], dim=1)  # [B, embed_dim + hidden_dim]
            dec_state = self.decoder_cell(cell_input, dec_state)  # [B, hidden_dim]

            # Project output
            logits = self.out_proj(torch.cat([dec_state, context], dim=1))  # [B, vocab_size]
            outputs[:, t] = logits

            # Teacher forcing
            use_teacher_forcing = torch.rand(1).item() < teacher_forcing_ratio
            top1 = logits.argmax(dim=-1)
            input_token = target_ids[:, t] if use_teacher_forcing else top1

        return outputs

    @torch.no_grad()
    def decode_greedy(
        self,
        gloss_ids: torch.Tensor,
        gloss_mask: Optional[torch.Tensor] = None,
        max_len: int = 25,
        vocab: Optional[ConversationalVocab] = None,
    ) -> List[Tuple[str, List[int]]]:
        """Greedy autoregressive decoding from gloss IDs to English sentence."""
        B = gloss_ids.size(0)
        enc_outputs, dec_state = self.encode(gloss_ids, gloss_mask)

        current_token = torch.full((B,), self.sos_id, dtype=torch.long, device=gloss_ids.device)
        finished = torch.zeros(B, dtype=torch.bool, device=gloss_ids.device)
        predictions = [[] for _ in range(B)]

        for _ in range(max_len):
            emb = self.english_embed(current_token)
            attn_weights = self.attention(dec_state, enc_outputs, gloss_mask)
            context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)

            cell_input = torch.cat([emb, context], dim=1)
            dec_state = self.decoder_cell(cell_input, dec_state)

            logits = self.out_proj(torch.cat([dec_state, context], dim=1))
            next_token = logits.argmax(dim=-1)

            for b in range(B):
                if not finished[b]:
                    tok = int(next_token[b].item())
                    if tok == self.eos_id:
                        finished[b] = True
                    else:
                        predictions[b].append(tok)

            if finished.all():
                break

            current_token = next_token

        results = []
        for b in range(B):
            token_ids = predictions[b]
            if vocab is not None:
                text_str = vocab.decode(token_ids, remove_special=True)
            else:
                text_str = " ".join(map(str, token_ids))
            results.append((text_str, token_ids))

        return results


class TwoStageConversationalPipeline(nn.Module):
    """End-to-End Two-Stage Conversational ISL Translation Pipeline.
    
    Stage A: Visual Pose (300-D) -> ISL Gloss Sequence (CTC)
    Stage B: ISL Gloss Sequence -> English Sentence (Seq2Seq Attention)
    """

    def __init__(
        self,
        visual_model: VisualToGlossCTCModel,
        translation_model: GlossToEnglishSeq2Seq,
        gloss_vocab: ConversationalVocab,
        english_vocab: ConversationalVocab,
    ):
        super().__init__()
        self.visual_to_gloss = visual_model
        self.gloss_to_english = translation_model
        self.gloss_vocab = gloss_vocab
        self.english_vocab = english_vocab

    def forward(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        feature_mask: torch.Tensor,
        target_gloss_ids: torch.Tensor,
        target_gloss_lengths: torch.Tensor,
        target_english_ids: torch.Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-task losses for both stages."""
        # Stage A: Visual to Gloss CTC
        log_probs, gloss_logits = self.visual_to_gloss(features, feature_lengths, feature_mask)

        # For CTC loss, strip padding and special tokens from targets if needed
        stage_a_loss = self.visual_to_gloss.compute_loss(
            log_probs,
            target_gloss_ids,
            feature_lengths,
            target_gloss_lengths,
        )

        # Stage B: Gloss to English Seq2Seq
        # Target gloss sequence with SOS/EOS/PAD mask
        gloss_pad_mask = target_gloss_ids != self.gloss_vocab.pad_id
        english_logits = self.gloss_to_english(
            target_gloss_ids,
            target_english_ids,
            gloss_mask=gloss_pad_mask,
            teacher_forcing_ratio=teacher_forcing_ratio,
        )

        # Stage B loss: CrossEntropy ignoring pad
        stage_b_loss = F.cross_entropy(
            english_logits[:, 1:].reshape(-1, english_logits.size(-1)),
            target_english_ids[:, 1:].reshape(-1),
            ignore_index=self.english_vocab.pad_id,
        )

        total_loss = stage_a_loss + stage_b_loss

        return {
            "total_loss": total_loss,
            "stage_a_loss": stage_a_loss,
            "stage_b_loss": stage_b_loss,
            "gloss_logits": gloss_logits,
            "english_logits": english_logits,
        }

    @torch.no_grad()
    def translate(
        self,
        features: torch.Tensor,
        feature_lengths: torch.Tensor,
        feature_mask: Optional[torch.Tensor] = None,
        max_english_len: int = 25,
        confidence_threshold: float = 0.35,
    ) -> List[Dict]:
        """Full inference pipeline: Pose -> Gloss -> English with confidence-based abstention."""
        self.eval()
        _, gloss_logits = self.visual_to_gloss(features, feature_lengths, feature_mask)
        stage_a_decodes = self.visual_to_gloss.decode_greedy(
            gloss_logits,
            feature_lengths,
            self.gloss_vocab,
            confidence_threshold=confidence_threshold,
        )

        B = features.size(0)
        device = features.device
        results = []

        # Check which samples have reliable glosses to pass to Stage B
        encoded_gloss_ids = []
        should_translate = []
        for d in stage_a_decodes:
            if d["abstained"] or len(d["token_ids"]) == 0:
                should_translate.append(False)
                encoded_gloss_ids.append(torch.tensor([self.gloss_vocab.unk_id], dtype=torch.long, device=device))
            else:
                should_translate.append(True)
                encoded_gloss_ids.append(torch.tensor(d["token_ids"], dtype=torch.long, device=device))

        # Pad gloss batch
        max_g_len = max(len(g) for g in encoded_gloss_ids)
        padded_g = torch.full((B, max_g_len), self.gloss_vocab.pad_id, dtype=torch.long, device=device)
        g_mask = torch.zeros((B, max_g_len), dtype=torch.bool, device=device)
        for i, g in enumerate(encoded_gloss_ids):
            padded_g[i, : len(g)] = g
            g_mask[i, : len(g)] = True

        predicted_english = self.gloss_to_english.decode_greedy(
            padded_g,
            gloss_mask=g_mask,
            max_len=max_english_len,
            vocab=self.english_vocab,
        )

        for b in range(B):
            d = stage_a_decodes[b]
            if not should_translate[b]:
                results.append({
                    "predicted_gloss": d["gloss"],
                    "predicted_gloss_ids": d["token_ids"],
                    "predicted_english": "[ABSTAIN: low visual confidence]",
                    "predicted_english_ids": [],
                    "confidence": d["confidence"],
                    "abstained": True,
                    "abstention_reason": "low_visual_confidence",
                })
            else:
                results.append({
                    "predicted_gloss": d["gloss"],
                    "predicted_gloss_ids": d["token_ids"],
                    "predicted_english": predicted_english[b][0],
                    "predicted_english_ids": predicted_english[b][1],
                    "confidence": d["confidence"],
                    "abstained": False,
                    "abstention_reason": None,
                })

        return results
