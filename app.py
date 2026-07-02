from __future__ import annotations
import math
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# =========================
# 0. Compilation optionnelle + dtypes
# =========================

def compile_model(model: nn.Module) -> nn.Module:
    return torch.compile(model) if hasattr(torch, "compile") else model


def get_default_dtype() -> torch.dtype:
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


# =========================
# 1. RoPE NTK moderne (LLaMA‑like) + cache paginé
# =========================

def ntk_scaled_positions(
    seq_len: int,
    past_len: int,
    max_position: int,
    scaling_factor: float,
    device: torch.device,
) -> torch.Tensor:
    """
    Positions NTK-scaled:
    - scaling logarithmique inspiré LLaMA-2/3
    - scaling > 1 quand total_len dépasse max_position
    """
    total_len = past_len + seq_len
    t = torch.arange(past_len, past_len + seq_len, device=device, dtype=torch.float32)

    if total_len <= max_position or scaling_factor == 1.0:
        return t

    # zone avant max_position inchangée
    over = t >= max_position
    t_over = t[over]

    # interpolation logarithmique douce
    # t' = max_position * (1 + log(1 + (t - max_position)/max_position) / log(scaling_factor))
    scaled = max_position * (
        1.0
        + torch.log1p((t_over - max_position) / max_position)
        / math.log(scaling_factor)
    )

    t_scaled = t.clone()
    t_scaled[over] = scaled
    return t_scaled


def build_rotary_cache_chunk(
    start: int,
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float,
    max_position: int,
    ntk_scaling: float,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    RoPE chunk: construit cos/sin pour un intervalle de positions [start, start+seq_len).
    Hd doit être pair.
    """
    assert head_dim % 2 == 0, "head_dim doit être pair pour RoPE"
    half_dim = head_dim // 2

    # inv_freq cacheable si besoin
    inv_freq = 1.0 / (
        base ** (2 * torch.arange(0, half_dim, device=device).float() / head_dim)
    )

    t = ntk_scaled_positions(
        seq_len=seq_len,
        past_len=start,
        max_position=max_position,
        scaling_factor=ntk_scaling,
        device=device,
    )  # (seq_len,)
    freqs = torch.einsum("t,d->td", t, inv_freq)  # (T, Hd/2)

    cos = torch.cos(freqs)[None, None, :, :].to(dtype=dtype)  # (1,1,T,Hd/2)
    sin = torch.sin(freqs)[None, None, :, :].to(dtype=dtype)  # (1,1,T,Hd/2)
    return cos, sin


def apply_rotary(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """
    x: (B, H, T, Hd)
    cos, sin: (1, 1, T_rope, Hd/2) déjà alignés sur la fenêtre courante.
    """
    B, H, T, Hd = x.shape
    half = Hd // 2
    x1, x2 = x[..., :half], x[..., half:]

    T_rope = cos.shape[2]
    T_eff = min(T, T_rope)

    cos_slice = cos[..., :T_eff, :]
    sin_slice = sin[..., :T_eff, :]

    x1_head = x1[..., :T_eff, :]
    x2_head = x2[..., :T_eff, :]

    x1_rot_head = x1_head * cos_slice - x2_head * sin_slice
    x2_rot_head = x1_head * sin_slice + x2_head * cos_slice

    if T_eff < T:
        x1_tail = x1[..., T_eff:, :]
        x2_tail = x2[..., T_eff:, :]
        x1_rot = torch.cat([x1_rot_head, x1_tail], dim=-2)
        x2_rot = torch.cat([x2_rot_head, x2_tail], dim=-2)
    else:
        x1_rot = x1_rot_head
        x2_rot = x2_rot_head

    return torch.cat([x1_rot, x2_rot], dim=-1)


# =========================
# 2. KV‑cache paginé + sliding window (dtype‑aware, O(1) index, contigu)
# =========================

class KVCache:
    """
    KV‑cache paginé avec sliding window:
    - pré‑allocation (B, H, max_len, Hd)
    - index courant
    - fenêtre active (on peut tronquer le passé)
    - implémentation O(1) via offset logique
    - sortie contiguë pour SDPA
    """

    def __init__(
        self,
        batch_size: int,
        n_heads: int,
        max_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        window_size: Optional[int] = None,
    ):
        self.B = batch_size
        self.H = n_heads
        self.max_len = max_len
        self.Hd = head_dim
        self.device = device
        self.dtype = dtype
        self.window_size = window_size or max_len

        self.k = torch.zeros(
            (batch_size, n_heads, max_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self.v = torch.zeros(
            (batch_size, n_heads, max_len, head_dim),
            device=device,
            dtype=dtype,
        )
        self.cur_len = 0
        self.offset = 0  # index logique de début de fenêtre

    def append(self, k_new: torch.Tensor, v_new: torch.Tensor) -> None:
        """
        k_new, v_new: (B, H, T, Hd)
        """
        B, H, T, Hd = k_new.shape
        assert B == self.B and H == self.H and Hd == self.Hd

        k_new = k_new.to(self.dtype)
        v_new = v_new.to(self.dtype)

        new_total = self.cur_len + T
        if new_total > self.max_len:
            overflow = new_total - self.max_len
            self.offset = (self.offset + overflow) % self.max_len
            self.cur_len = self.max_len - T

        idx_start = (self.offset + self.cur_len) % self.max_len
        idx_end = (idx_start + T) % self.max_len

        if idx_start < idx_end:
            self.k[:, :, idx_start:idx_end, :] = k_new
            self.v[:, :, idx_start:idx_end, :] = v_new
        else:
            first = self.max_len - idx_start
            self.k[:, :, idx_start:, :] = k_new[:, :, :first, :]
            self.v[:, :, idx_start:, :] = v_new[:, :, :first, :]
            if T - first > 0:
                self.k[:, :, :T - first, :] = k_new[:, :, first:, :]
                self.v[:, :, :T - first, :] = v_new[:, :, first:, :]

        self.cur_len = min(self.cur_len + T, self.max_len)

        if self.cur_len > self.window_size:
            shrink = self.cur_len - self.window_size
            self.offset = (self.offset + shrink) % self.max_len
            self.cur_len = self.window_size

    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Renvoie (k, v) tronqués à cur_len: (B, H, cur_len, Hd), contigu.
        """
        if self.cur_len == 0:
            empty = self.k[:, :, :0, :]
            return empty, empty

        start = self.offset
        end = (self.offset + self.cur_len) % self.max_len

        if start < end:
            k_out = self.k[:, :, start:end, :]
            v_out = self.v[:, :, start:end, :]
        else:
            k_out = torch.cat(
                [self.k[:, :, start:, :], self.k[:, :, :end, :]],
                dim=2,
            )
            v_out = torch.cat(
                [self.v[:, :, start:, :], self.v[:, :, :end, :]],
                dim=2,
            )

        return k_out.contiguous(), v_out.contiguous()


# =========================
# 3. RMSNorm + SwiGLU (LLaMA‑style)
# =========================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(norm + self.eps)
        return self.weight * x


def swiglu(x: torch.Tensor, proj: nn.Linear) -> torch.Tensor:
    """
    SwiGLU avec scaling 2/3 comme LLaMA.
    """
    x_in = proj(x)  # (B, T, 2*F)
    x1, x2 = x_in.chunk(2, dim=-1)
    return (2.0 / 3.0) * F.silu(x2) * x1


# =========================
# 4. FlashAttention wrapper + causal mask vectorisé (BF16-safe)
# =========================

def build_causal_additive_mask(
    seq_len: int,
    past_len: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """
    Mask causal additif pour SDPA:
    - shape (1, 1, T, T_total)
    - valeurs 0 ou min(dtype)
    - vectorisé
    """
    total_len = past_len + seq_len
    neg_inf = torch.finfo(dtype).min

    i = torch.arange(seq_len, device=device).unsqueeze(-1)  # (T,1)
    j = torch.arange(total_len, device=device).unsqueeze(0)  # (1,T_total)

    # autorisé: j <= past_len + i
    allowed = j <= (past_len + i)
    mask = torch.where(allowed, torch.zeros((), dtype=dtype, device=device), torch.full((), neg_inf, dtype=dtype, device=device))
    return mask[None, None, :, :]  # (1,1,T,T_total)


def flash_attention_or_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    is_causal: bool,
    dropout_p: float,
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q, k, v,
        attn_mask=attn_mask,
        dropout_p=dropout_p,
        is_causal=is_causal,
    )


# =========================
# 5. Bloc décoder causal moderne (parallel attention+MLP)
# =========================

class CausalDecoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dim_feedforward: int,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.1,
    ):
        super().__init__()
        assert d_model % n_heads == 0, "d_model doit être divisible par n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        self.norm_attn = RMSNorm(d_model)
        self.norm_mlp = RMSNorm(d_model)

        self.mlp_in = nn.Linear(d_model, 2 * dim_feedforward, bias=False)
        self.mlp_out = nn.Linear(dim_feedforward, d_model, bias=False)

        self.attn_dropout = nn.Dropout(attn_dropout)
        self.mlp_dropout = nn.Dropout(mlp_dropout)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        x = x.view(B, T, self.n_heads, self.head_dim)
        return x.permute(0, 2, 1, 3)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, T, Hd = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(B, T, H * Hd)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: KVCache,
        rope_base: float,
        rope_max_position: int,
        rope_ntk_scaling: float,
        attn_dropout_p: float,
    ) -> Tuple[torch.Tensor, KVCache]:
        """
        x: (B, T, D)
        kv_cache: KVCache
        """
        B, T, D = x.shape
        device = x.device
        dtype = x.dtype

        x_attn = self.norm_attn(x)
        x_mlp = self.norm_mlp(x)

        qkv = self.qkv_proj(x_attn)
        q, k, v = qkv.chunk(3, dim=-1)

        q = self._split_heads(q)  # (B, H, T, Hd)
        k = self._split_heads(k)  # (B, H, T, Hd)
        v = self._split_heads(v)  # (B, H, T, Hd)

        past_len = kv_cache.cur_len

        cos, sin = build_rotary_cache_chunk(
            start=past_len,
            seq_len=T,
            head_dim=self.head_dim,
            device=device,
            base=rope_base,
            max_position=rope_max_position,
            ntk_scaling=rope_ntk_scaling,
            dtype=dtype,
        )

        q = apply_rotary(q, cos, sin)
        k = apply_rotary(k, cos, sin)

        kv_cache.append(k, v)
        k_all, v_all = kv_cache.get()  # (B,H,L,Hd)
        total_len = kv_cache.cur_len

        attn_mask = build_causal_additive_mask(
            seq_len=T,
            past_len=total_len - T,
            device=device,
            dtype=dtype,
        )

        y = flash_attention_or_sdpa(
            q, k_all, v_all,
            attn_mask=attn_mask,
            is_causal=False,  # mask explicite
            dropout_p=attn_dropout_p,
        )  # (B,H,T,Hd)

        y = self._merge_heads(y)  # (B,T,D)
        y = self.attn_dropout(y)
        x_attn_out = self.o_proj(y)

        y_mlp = swiglu(x_mlp, self.mlp_in)
        y_mlp = self.mlp_out(y_mlp)
        y_mlp = self.mlp_dropout(y_mlp)

        # parallel residual
        x = x + x_attn_out + y_mlp
        return x, kv_cache


# =========================
# 6. Modèle LM causal complet
# =========================

class CausalDecoderLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        n_layers: int = 6,
        n_heads: int = 8,
        max_len: int = 2048,
        attn_dropout: float = 0.0,
        mlp_dropout: float = 0.1,
        rope_base: float = 10000.0,
        rope_ntk_scaling: float = 1.5,
        rope_max_position: int = 2048,
        window_size: Optional[int] = None,
        emb_dropout: float = 0.0,
    ):
        super().__init__()
        assert d_model % n_heads == 0

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_len = max_len
        self.head_dim = d_model // n_heads
        self.rope_base = rope_base
        self.rope_ntk_scaling = rope_ntk_scaling
        self.rope_max_position = rope_max_position
        self.window_size = window_size or max_len

        self.default_dtype = get_default_dtype()

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.emb_dropout = nn.Dropout(emb_dropout)

        self.layers = nn.ModuleList(
            [
                CausalDecoderBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    dim_feedforward=4 * d_model,
                    attn_dropout=attn_dropout,
                    mlp_dropout=mlp_dropout,
                )
                for _ in range(n_layers)
            ]
        )

        self.norm_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def init_kv_caches(
        self,
        batch_size: int,
        device: torch.device,
    ) -> List[KVCache]:
        return [
            KVCache(
                batch_size=batch_size,
                n_heads=self.n_heads,
                max_len=self.max_len,
                head_dim=self.head_dim,
                device=device,
                dtype=self.default_dtype,
                window_size=self.window_size,
            )
            for _ in range(self.n_layers)
        ]

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: Optional[List[KVCache]] = None,
    ) -> Tuple[torch.Tensor, List[KVCache]]:
        """
        input_ids: (B, T)
        kv_caches: liste de KVCache par couche ou None
        """
        B, T = input_ids.shape
        if T > self.max_len:
            raise ValueError("Sequence length exceeds max_len")

        device = input_ids.device

        x = self.tok_emb(input_ids)  # (B,T,D)
        x = x.to(self.default_dtype)
        x = self.emb_dropout(x)

        if kv_caches is None:
            kv_caches = self.init_kv_caches(B, device)

        new_caches: List[KVCache] = []
        for i, layer in enumerate(self.layers):
            kv_cache_i = kv_caches[i]
            x, kv_cache_i = layer(
                x,
                kv_cache_i,
                rope_base=self.rope_base,
                rope_max_position=self.rope_max_position,
                rope_ntk_scaling=self.rope_ntk_scaling,
                attn_dropout_p=0.0,
            )
            new_caches.append(kv_cache_i)

        x = self.norm_f(x)
        logits = self.head(x.float())  # head en FP32 pour stabilité
        return logits, new_caches


# =========================
# 7. Value head pour RL
# =========================

class ValueHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.value = nn.Linear(d_model, 1)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: (B,T,D)
        return self.value(hidden).squeeze(-1)  # (B,T)


# =========================
# 8. REINFORCE / PPO moderne (KL + entropie + bootstrap)
# =========================

def reinforce_step(
    logprobs: torch.Tensor,
    old_logprobs: torch.Tensor,
    values: torch.Tensor,
    rewards: torch.Tensor,
    mask: torch.Tensor,
    gamma: float = 0.99,
    lam: float = 0.95,
    entropy_coef: float = 0.01,
    kl_coef: float = 0.1,
    advantage_clip: float = 5.0,
    value_clip: float = 0.2,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    logprobs: (B,T)
    old_logprobs: (B,T)
    values: (B,T)
    rewards: (B,T)
    mask: (B,T) bool, True = token actif (hors padding/prompt)
    """
    device = logprobs.device
    B, T = logprobs.shape

    # returns avec bootstrap sur dernier value
    returns = torch.zeros_like(rewards)
    for b in range(B):
        G = values[b, -1].item()
        for t in reversed(range(T)):
            if mask[b, t]:
                G = rewards[b, t] + gamma * G
                returns[b, t] = G
            else:
                G = values[b, t].item()
                returns[b, t] = 0.0

    # GAE masqué
    deltas = rewards + gamma * F.pad(values[:, 1:], (0, 1)) - values
    deltas = deltas * mask.float()
    advantages = torch.zeros_like(deltas)
    gae = torch.zeros(B, device=device)
    for t in reversed(range(T)):
        gae = deltas[:, t] + gamma * lam * gae
        advantages[:, t] = gae
        gae = gae * mask[:, t].float()

    advantages = torch.clamp(advantages, -advantage_clip, advantage_clip)

    adv_masked = advantages[mask]
    adv_mean = adv_masked.mean()
    adv_std = adv_masked.std(unbiased=False) + 1e-8
    advantages = (advantages - adv_mean) / adv_std

    # PPO ratio
    ratio = torch.exp(logprobs - old_logprobs)  # (B,T)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - 0.2, 1.0 + 0.2) * advantages
    loss_policy = -torch.min(unclipped, clipped)[mask].mean()

    # value loss avec clipping
    values_clipped = values + torch.clamp(returns - values, -value_clip, value_clip)
    loss_value_unclipped = F.mse_loss(values[mask], returns[mask])
    loss_value_clipped = F.mse_loss(values_clipped[mask], returns[mask])
    loss_value = torch.max(loss_value_unclipped, loss_value_clipped)

    # entropie correcte: H = - sum p log p
    probs = torch.exp(logprobs)
    entropy = -(probs[mask] * logprobs[mask]).mean()
    loss_entropy = -entropy_coef * entropy

    # KL approx: E[p_old * (log p_old - log p)]
    probs_old = torch.exp(old_logprobs)
    kl = (probs_old[mask] * (old_logprobs[mask] - logprobs[mask])).mean()
    loss_kl = kl_coef * kl

    loss = loss_policy + 0.5 * loss_value + loss_entropy + loss_kl
    return loss, advantages
