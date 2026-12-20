"""PyTorch Deep Learning architectures for 3-year multi-horizon FIFA career forecasting.

All 7 models follow a unified multi-horizon multi-task interface:
  Input:  x of shape (batch_size, seq_len=3, input_dim=58)
  Output: (pred_deltas, trend_logits, attn_weights)
    - pred_deltas:  (batch_size, horizon=3) predicted cumulative ΔOVR at [t+1, t+2, t+3]
    - trend_logits: (batch_size, 3) logits for 3-year career trajectory [Decline, Stable, Rise]
    - attn_weights: (batch_size, seq_len) interpretable temporal attention weights or None
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MultiHorizonHead(nn.Module):
    """Shared projection followed by 3-step regression (ΔOVR t+1..t+3) and 3-class trend heads."""

    def __init__(self, in_dim: int, horizon: int = 3, hidden_dim: int = 64, dropout: float = 0.2):
        super().__init__()
        self.shared = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.reg_head = nn.Linear(hidden_dim, horizon)
        self.cls_head = nn.Linear(hidden_dim, 3)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.shared(h)
        pred_deltas = self.reg_head(z)
        trend_logits = self.cls_head(z)
        return pred_deltas, trend_logits


class MLPBaseline(nn.Module):
    """Flattened Multi-Layer Perceptron baseline (ignores explicit temporal structure)."""

    def __init__(self, input_dim: int, seq_len: int, horizon: int = 3, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim * seq_len, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = MultiHorizonHead(hidden_dim, horizon=horizon, hidden_dim=hidden_dim // 2, dropout=dropout)

    def forward(self, x: torch.Tensor):
        h = self.net(x)
        pred_deltas, trend_logits = self.head(h)
        return pred_deltas, trend_logits, None


class VanillaRNNModel(nn.Module):
    """2-layer Vanilla RNN (tanh) using final hidden state."""

    def __init__(self, input_dim: int, horizon: int = 3, hidden_dim: int = 96, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.rnn = nn.RNN(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = MultiHorizonHead(hidden_dim, horizon=horizon, hidden_dim=hidden_dim // 2, dropout=dropout)

    def forward(self, x: torch.Tensor):
        out, _ = self.rnn(x)
        pred_deltas, trend_logits = self.head(out[:, -1, :])
        return pred_deltas, trend_logits, None


class LSTMModel(nn.Module):
    """2-layer LSTM using final hidden state."""

    def __init__(self, input_dim: int, horizon: int = 3, hidden_dim: int = 96, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = MultiHorizonHead(hidden_dim, horizon=horizon, hidden_dim=hidden_dim // 2, dropout=dropout)

    def forward(self, x: torch.Tensor):
        out, _ = self.lstm(x)
        pred_deltas, trend_logits = self.head(out[:, -1, :])
        return pred_deltas, trend_logits, None


class GRUModel(nn.Module):
    """2-layer GRU using final hidden state."""

    def __init__(self, input_dim: int, horizon: int = 3, hidden_dim: int = 96, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = MultiHorizonHead(hidden_dim, horizon=horizon, hidden_dim=hidden_dim // 2, dropout=dropout)

    def forward(self, x: torch.Tensor):
        out, _ = self.gru(x)
        pred_deltas, trend_logits = self.head(out[:, -1, :])
        return pred_deltas, trend_logits, None


class AdditiveTemporalAttention(nn.Module):
    """Bahdanau-style additive temporal attention pooling."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, seq_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.score(seq_out).squeeze(-1)
        weights = torch.softmax(logits, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), seq_out).squeeze(1)
        return context, weights


class LSTMAttentionModel(nn.Module):
    """2-layer Bidirectional LSTM + Additive Temporal Attention."""

    def __init__(self, input_dim: int, horizon: int = 3, hidden_dim: int = 96, num_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = AdditiveTemporalAttention(hidden_dim * 2)
        self.head = MultiHorizonHead(hidden_dim * 4, horizon=horizon, hidden_dim=hidden_dim, dropout=dropout)

    def forward(self, x: torch.Tensor):
        z = self.input_proj(x)
        out, _ = self.lstm(z)
        context, weights = self.attn(out)
        combined = torch.cat([context, out[:, -1, :]], dim=-1)
        pred_deltas, trend_logits = self.head(combined)
        return pred_deltas, trend_logits, weights


class Seq2SeqAttentionModel(nn.Module):
    """Autoregressive Seq2Seq Encoder-Decoder with Bahdanau Cross-Attention for 3-year forecasting.

    Encoder: 2-layer BiLSTM over past seasons [t-2, t-1, t].
    Decoder: Autoregressive LSTMCell unrolling over future horizons [t+1, t+2, t+3],
             computing step-specific cross-attention over encoder states at each future year.
    """

    def __init__(self, input_dim: int, horizon: int = 3, hidden_dim: int = 96, dropout: float = 0.25):
        super().__init__()
        self.horizon = horizon
        self.hidden_dim = hidden_dim
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.encoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        enc_dim = hidden_dim * 2
        self.init_h = nn.Linear(enc_dim, hidden_dim)
        self.init_c = nn.Linear(enc_dim, hidden_dim)

        # Bahdanau Cross-Attention: score(h_dec, h_enc_t)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim)
        self.W_enc = nn.Linear(enc_dim, hidden_dim)
        self.v_attn = nn.Linear(hidden_dim, 1)

        self.step_emb = nn.Embedding(horizon, 16)
        self.decoder_cell = nn.LSTMCell(input_size=enc_dim + 1 + 16, hidden_size=hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.step_out = nn.Sequential(
            nn.LayerNorm(hidden_dim + enc_dim),
            nn.Linear(hidden_dim + enc_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.trend_head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + enc_dim),
            nn.Linear(hidden_dim * 2 + enc_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor):
        bsz = x.size(0)
        z = self.input_proj(x)
        enc_out, _ = self.encoder(z)  # (B, T, 2H)
        enc_last = enc_out[:, -1, :]

        h_dec = torch.tanh(self.init_h(enc_last))
        c_dec = torch.tanh(self.init_c(enc_last))

        prev_delta = torch.zeros(bsz, 1, device=x.device, dtype=x.dtype)
        preds = []
        attn_steps = []
        dec_states = []

        enc_proj = self.W_enc(enc_out)  # (B, T, H)
        for k in range(self.horizon):
            # Cross-attention over encoder timesteps
            dec_proj = self.W_dec(h_dec).unsqueeze(1)  # (B, 1, H)
            scores = self.v_attn(torch.tanh(enc_proj + dec_proj)).squeeze(-1)  # (B, T)
            weights = torch.softmax(scores, dim=-1)  # (B, T)
            ctx = torch.bmm(weights.unsqueeze(1), enc_out).squeeze(1)  # (B, 2H)

            step_idx = torch.full((bsz,), k, device=x.device, dtype=torch.long)
            s_emb = self.step_emb(step_idx)
            dec_in = torch.cat([ctx, prev_delta, s_emb], dim=-1)
            h_dec, c_dec = self.decoder_cell(dec_in, (h_dec, c_dec))
            h_drop = self.dropout(h_dec)

            step_delta = self.step_out(torch.cat([h_drop, ctx], dim=-1))  # (B, 1)
            preds.append(step_delta)
            attn_steps.append(weights)
            dec_states.append(h_dec)
            prev_delta = step_delta

        pred_deltas = torch.cat(preds, dim=-1)  # (B, 3)
        avg_attn = torch.stack(attn_steps, dim=1).mean(dim=1)  # (B, T)
        trend_in = torch.cat([dec_states[0], dec_states[-1], enc_last], dim=-1)
        trend_logits = self.trend_head(trend_in)
        return pred_deltas, trend_logits, avg_attn


class TemporalTransformerModel(nn.Module):
    """Temporal Transformer Encoder with learnable positional embeddings and attention pooling."""

    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        horizon: int = 3,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.attn = AdditiveTemporalAttention(d_model)
        self.head = MultiHorizonHead(d_model * 2, horizon=horizon, hidden_dim=d_model, dropout=dropout)

    def forward(self, x: torch.Tensor):
        z = self.input_proj(x) + self.pos_emb[:, : x.size(1), :]
        out = self.encoder(z)
        context, weights = self.attn(out)
        combined = torch.cat([context, out[:, -1, :]], dim=-1)
        pred_deltas, trend_logits = self.head(combined)
        return pred_deltas, trend_logits, weights


def build_model(model_name: str, input_dim: int, seq_len: int, horizon: int = 3) -> nn.Module:
    name = model_name.lower()
    if name == "mlp":
        return MLPBaseline(input_dim=input_dim, seq_len=seq_len, horizon=horizon)
    if name == "rnn":
        return VanillaRNNModel(input_dim=input_dim, horizon=horizon)
    if name == "lstm":
        return LSTMModel(input_dim=input_dim, horizon=horizon)
    if name == "gru":
        return GRUModel(input_dim=input_dim, horizon=horizon)
    if name == "lstm_attention":
        return LSTMAttentionModel(input_dim=input_dim, horizon=horizon)
    if name == "seq2seq_attention":
        return Seq2SeqAttentionModel(input_dim=input_dim, horizon=horizon)
    if name == "transformer":
        return TemporalTransformerModel(input_dim=input_dim, seq_len=seq_len, horizon=horizon)
    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
