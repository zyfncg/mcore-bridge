# Copyright (c) ModelScope Contributors. All rights reserved.
#
# Megatron-Core bridge for Gemma4-26B-A4B.
#
# Architecture (HF Gemma4ForConditionalGeneration, 30 decoder layers)
# ───────────────────────────────────────────────────────────────────
#   Attention (GQA, per-layer kind decided by idx % 6):
#     sliding layers (idx % 6 != 5):  16 Q heads, 8 KV heads,  head_dim=256
#     global  layers (idx % 6 == 5):  16 Q heads, 2 KV heads,  head_dim=512,
#                                      attention_k_eq_v=True (V=K)
#   FFN: GLU with gelu_pytorch_tanh gate (mcore flag: `geglu_tanh=True`)
#   Per layer: dense MLP and MoE branch in parallel (128 experts, top-8 routing,
#              moe_intermediate_size=704)
#   Norms: RMSNorm with `x * weight` semantics (NOT `x * (1+weight)`),
#          backed by te.RMSNorm (zero_centered_gamma=False)
#   LM head: tied to embed_tokens (we copy embed → lm_head during weight load
#            and set untie_embeddings_and_output_weights=True on the mcore side)
#
# Per-layer forward (matches HF Gemma4TextDecoderLayer)
# ──────────────────────────────────────────────────────
#   residual = x
#   x = input_norm(x); x = attn(x); x = post_attn_norm(x); x = residual + x
#   residual = x
#   # dense branch
#   d = pre_feedforward_layernorm(x); d = dense_mlp(d); d = post_feedforward_layernorm_1(d)
#   # MoE branch
#   m = pre_feedforward_layernorm_2(x); m = moe(m); m = post_feedforward_layernorm_2(m)
#   combined = post_feedforward_layernorm(d + m)
#   x = (residual + combined) * layer_scalar
#
# Class layout
# ────────────
#   Gemma4RMSNorm          — te.RMSNorm subclass (zero_centered_gamma=False) for
#                            HF-Gemma4 `x * weight` semantics; adds sharded_state_dict
#                            so mcore dist-checkpointing can recurse through it
#   Gemma4Router           — per-layer MoE router (norm + scale + softmax + topk)
#   Gemma4Experts          — EP-aware local expert FFN backed by te.GroupedLinear
#                            (one fused kernel for all local experts)
#   Gemma4SelfAttention    — sliding-window attention; subclass of mcore SelfAttention
#                            that injects v_norm via get_query_key_value_tensors
#   _GlobalAttnStub        — placeholder replacing inner.self_attention on global
#                            layers; exposes only linear_qkv.layer_norm_weight
#                            (the only tensor borrowed by Gemma4FullAttn forward)
#   Gemma4FullAttn         — global attention with head_dim=512, k_eq_v=True;
#                            uses mcore ColumnParallelLinear/RowParallelLinear
#                            and mcore RoPE; runs SP all-gather around SDPA
#   Gemma4MLP              — dense MLP with post_mlp_layernorm baked in
#   Gemma4TransformerLayer — wraps mcore TransformerLayer; orchestrates SWA vs
#                            Full, dense + MoE parallel branches, layer_scalar
#   Gemma4Bridge           — HF safetensors → mcore weight loading; pos-id,
#                            embed-scale, and logit-softcap hooks; sets
#                            `hetereogenous_dist_checkpoint=True` so dist
#                            checkpoint accepts heterogeneous layer layouts

import copy
import math
import os

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

# flash-attention 3 (with fa2 fallback) for sliding-window layers. We avoid
# TE/cuDNN here because cuDNN 9.10.x's SWA kernel intermittently crashes at
# seq_len 16384 (CUDNN_STATUS_INTERNAL_ERROR), and fa3 is ~1.75× faster than
# fa2 on our SWA shape (H100 bf16, B=1 S=16384 NH=16 NG=8 HD=256).
try:
    from flash_attn_3.flash_attn_interface import flash_attn_func as _fa3_flash_attn_func
except Exception:  # pragma: no cover
    _fa3_flash_attn_func = None
try:
    from flash_attn import flash_attn_func as _fa2_flash_attn_func
except Exception:  # pragma: no cover
    _fa2_flash_attn_func = None

from mcore_bridge.bridge import GPTBridge
from ..constant import ModelType
from ..register import ModelMeta, register_model
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.mlp import MLP
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
from megatron.core.models.common.embeddings.rope_utils import (
    _apply_rotary_pos_emb_bshd as mcore_apply_rope_bshd,
)


# ── Skip list for HF keys that have no mcore counterpart ────────────────────
_SKIP_KEY_PREFIXES = (
    'model.language_model.model.embed_tokens_per_layer',
    'model.language_model.model.per_layer_model_projection',
    'model.language_model.model.per_layer_projection_norm',
    '.per_layer_input_gate',
    '.per_layer_projection',
    '.post_per_layer_input_norm',
    'model.vision_tower',
    'model.audio_tower',
    'model.embed_vision',
    'model.embed_audio',
    'model.multi_modal_projector',
)


# ── Gemma4 RMSNorm ──────────────────────────────────────────────────────────

# We use TransformerEngine's fused RMSNorm kernel for all learnable RMSNorm
# instances in the Gemma4 graph. Compared to a hand-rolled
# `x * pow(mean_squared, -0.5) * weight` (HF's reference impl):
#
# - Numerically equivalent to bf16 LSB precision (bf16 max diff ≤ 7.8e-3
#   on inputs of magnitude ~5, which is the bf16 spacing at that magnitude;
#   fp32 max diff ≤ 9.5e-7 — last fp32 bit difference between rsqrt and
#   pow(-0.5))
# - HF Gemma4 uses x * weight (NOT x * (1 + weight)) → zero_centered_gamma=False
# - Gradient max diff ~1e-4 in bf16 (well below typical bf16 grad noise)
# - Get fused TE CUDA kernel for free
#
# For the unscaled (no-weight) RMSNorm used by v_norm, callers use
# `F.rms_norm(x, shape, weight=None, eps)` directly — see Gemma4FullAttn._v_norm
# and Gemma4SelfAttention._apply_v_norm.

try:
    import transformer_engine.pytorch as te_pytorch
    _TE_RMSNORM_BASE = te_pytorch.RMSNorm
except ImportError:
    te_pytorch = None
    _TE_RMSNORM_BASE = None


if _TE_RMSNORM_BASE is not None:
    class Gemma4RMSNorm(_TE_RMSNORM_BASE):
        """TE-backed RMSNorm with Gemma4 semantics.

        - HF Gemma4 uses `x * weight` (not `x * (1 + weight)`), so
          `zero_centered_gamma=False` (TE default).
        - Init weight=ones(dim), matching HF's reference impl before HF
          weights are loaded.
        - Numerically equivalent to HF's `x * pow(mean_squared, -0.5) * weight`
          at bf16 training precision; fp32 max diff is at the rsqrt-vs-pow
          last-bit level (≤ 1e-6).
        - Adds a `sharded_state_dict` method so mcore's distributed checkpoint
          machinery (e.g. MLP.sharded_state_dict) can recurse into it; falls
          back to the standard `make_sharded_tensors_for_checkpoint` helper.
        """

        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__(dim, eps=eps, zero_centered_gamma=False)

        def sharded_state_dict(self, prefix: str = '', sharded_offsets=(), metadata=None):
            """Standard mcore-compatible sharded state dict (no TP/EP sharding for layer norms)."""
            from megatron.core.transformer.utils import make_sharded_tensors_for_checkpoint
            sd = self.state_dict(prefix='', keep_vars=True)
            return make_sharded_tensors_for_checkpoint(sd, prefix, {}, sharded_offsets)
else:
    Gemma4RMSNorm = None  # type: ignore[assignment]


# ── Gemma4 Router (mirrors HF Gemma4TextRouter) ──────────────────────────────

class Gemma4Router(nn.Module):
    """Replicates HF Gemma4TextRouter:
      norm(hidden) * scale * scalar_root_size → proj → softmax → topk → normalize → * per_expert_scale
    """
    def __init__(self, hidden_size: int, num_experts: int, top_k: int, eps: float = 1e-6):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.norm = Gemma4RMSNorm(hidden_size, eps=eps)
        # scale: element-wise scale applied to normed hidden (shape [hidden_size])
        self.scale = nn.Parameter(torch.ones(hidden_size))
        # scalar_root_size = 1/sqrt(hidden_size) — fixed, not trainable
        self.scalar_root_size = 1.0 / math.sqrt(hidden_size)
        # router projection: hidden_size → num_experts
        self.proj = nn.Linear(hidden_size, num_experts, bias=False)
        # per-expert scale applied to selected top-k weights
        self.per_expert_scale = nn.Parameter(torch.ones(num_experts))

    def forward(self, hidden_states: torch.Tensor):
        """
        Args:
            hidden_states: [T, H] where T = B*S (flattened tokens)
        Returns:
            router_probabilities: [T, E]
            top_k_weights:        [T, K]
            top_k_index:          [T, K]
        """
        x = self.norm(hidden_states)
        x = x * self.scale * self.scalar_root_size
        expert_scores = self.proj(x)                          # [T, E]
        router_probabilities = F.softmax(expert_scores, dim=-1)
        top_k_weights, top_k_index = torch.topk(router_probabilities, k=self.top_k, dim=-1)
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = top_k_weights * self.per_expert_scale[top_k_index]
        return router_probabilities, top_k_weights, top_k_index


# ── Gemma4 Experts (EP-aware, mirrors HF Gemma4TextExperts) ──────────────────

class Gemma4Experts(nn.Module):
    """EP-aware local expert computation for Gemma4, backed by te.GroupedLinear.

    Each EP rank holds `num_local_experts = num_experts / ep_size` experts.
    The token dispatch/combine (all-to-all) is managed externally by
    MoEAlltoAllTokenDispatcher; this module only computes the local expert FFN.

    Implementation: `te.GroupedLinear` runs N independent GEMMs in a single
    fused CUDA kernel. Compared to the old per-expert F.linear loop:

      - One kernel launch instead of 2*N per step (lower CPU/launch overhead)
      - Better SM utilization on small per-expert token counts
      - Native gradient flow through all weights even when some experts get
        zero tokens (validated empirically), so we don't need a manual
        zero-token fallback to keep overlap_grad_reduce happy

    Weight layout
    -------------
    `te.GroupedLinear(num_gemms=N, ...)` exposes `weight0, weight1, ..., weightN-1`
    as separate `nn.Parameter`s. We expose two convenience views for weight
    loading and inspection — `gate_up_proj` and `down_proj` — that build a
    stacked [E, *out, *in] tensor on the fly from the underlying weights.

    Each underlying weight is tagged with the mcore EP convention:
      - `param.allreduce = False`  → skip DP all-reduce (these are EP-sharded)
      - `param.tensor_model_parallel = False` → no TP inside experts
    """

    def __init__(self, num_local_experts: int, hidden_size: int,
                 moe_intermediate_size: int, params_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        self.num_local_experts     = num_local_experts
        self.hidden_size           = hidden_size
        self.moe_intermediate_size = moe_intermediate_size

        # Two grouped linears: fc1 = gate_up_proj fused (out = 2*I), fc2 = down_proj.
        # No bias, no parallel_mode (EP all-to-all is handled by the dispatcher).
        self.fc1 = te_pytorch.GroupedLinear(
            num_gemms=num_local_experts,
            in_features=hidden_size,
            out_features=2 * moe_intermediate_size,
            bias=False,
            params_dtype=params_dtype,
            device='cuda',
        )
        self.fc2 = te_pytorch.GroupedLinear(
            num_gemms=num_local_experts,
            in_features=moe_intermediate_size,
            out_features=hidden_size,
            bias=False,
            params_dtype=params_dtype,
            device='cuda',
        )

        # Mark all expert weights as EP-only (skip DP all-reduce; mcore's
        # distributed optimizer will still place them on the correct EP shard).
        self._set_param_attrs()

    def _set_param_attrs(self):
        """Tag the underlying GroupedLinear weights as expert-parallel.

        TE's GroupedLinear stores weights as `weight0, weight1, ..., weightN-1`.
        We need each to skip the regular DP all-reduce (they're already
        EP-sharded so different ranks hold different experts). Without this
        flag, mcore DDP would treat them as DP-replicated and the resulting
        all-reduce would corrupt expert-parallel gradients.
        """
        for gl in (self.fc1, self.fc2):
            for e in range(self.num_local_experts):
                p = getattr(gl, f'weight{e}')
                p.allreduce = False
                p.tensor_model_parallel = False

    # ── Convenience views for weight loading ────────────────────────────────
    # Existing `_load_extra_weights` and the EP-fallback path in
    # Gemma4TransformerLayer.forward index the experts as
    # `experts.gate_up_proj[local_idx]` and `experts.down_proj[local_idx]`.
    # We preserve that interface by exposing virtual stacked tensors that
    # delegate read/write to the underlying GroupedLinear weight slots.

    class _StackedExpertView:
        """Lazy [E, out_features, in_features] view over GroupedLinear weights.

        Supports:
          - `view[i]` → individual expert weight (live reference, in-place writes propagate)
          - `view.copy_(stacked_tensor)` → copy E expert slices in one shot
        Used by `_load_extra_weights` and the EP-fallback forward path.
        """
        def __init__(self, grouped_linear, num_local_experts):
            self._gl = grouped_linear
            self._n = num_local_experts

        def __getitem__(self, idx):
            return getattr(self._gl, f'weight{int(idx)}')

        def __len__(self):
            return self._n

        @torch.no_grad()
        def copy_(self, src: torch.Tensor):
            assert src.shape[0] == self._n, \
                f'expected first dim = num_local_experts={self._n}, got {src.shape[0]}'
            for e in range(self._n):
                getattr(self._gl, f'weight{e}').copy_(src[e])

    @property
    def gate_up_proj(self) -> '_StackedExpertView':
        return Gemma4Experts._StackedExpertView(self.fc1, self.num_local_experts)

    @property
    def down_proj(self) -> '_StackedExpertView':
        return Gemma4Experts._StackedExpertView(self.fc2, self.num_local_experts)

    # ── Forward ─────────────────────────────────────────────────────────────

    def forward(self, hidden_states: torch.Tensor,
                tokens_per_expert: torch.Tensor,
                permuted_probs: torch.Tensor) -> torch.Tensor:
        """Process tokens dispatched to this rank's local experts.

        Args:
            hidden_states:    [local_T, H]  — tokens sorted by local expert index
            tokens_per_expert:[num_local_experts] int — how many tokens each expert gets
            permuted_probs:   [local_T]     — per-token routing weight (already permuted)
        Returns:
            [local_T, H]  — weighted expert outputs (same order as input)
        """
        # `te.GroupedLinear.forward(inp, m_splits)` runs num_gemms independent
        # GEMMs in one fused kernel. We give it the entire permuted token
        # buffer and the per-expert token counts.
        m_splits = tokens_per_expert.tolist() if isinstance(tokens_per_expert, torch.Tensor) \
            else list(tokens_per_expert)

        # fc1: [T, H] → [T, 2I]. When all m_splits are 0 this returns [0, 2I]
        # but autograd still threads gradients through every weight, which
        # is what overlap_grad_reduce needs.
        fc1_out = self.fc1(hidden_states, m_splits)
        gate, up = fc1_out.chunk(2, dim=-1)
        h = F.gelu(gate, approximate='tanh') * up                # [T, I]

        # fc2: [T, I] → [T, H]
        out = self.fc2(h, m_splits)

        # Per-token routing weight (already permuted to expert-sorted order)
        if hidden_states.nelement() != 0:
            out = out * permuted_probs.unsqueeze(-1).to(out.dtype)
        return out.to(hidden_states.dtype)


# ── Gemma4 SelfAttention (SWA) ───────────────────────────────────────────────


class _Gemma4SDPACoreAttention(nn.Module):
    """fa3 (with fa2 fallback) replacement for TE's DotProductAttention on
    sliding-window layers.

    Why not TE/cuDNN/SDPA: cuDNN 9.10.x's SWA kernel intermittently crashes
    at S=16384 (cuDNN 9.13.1 just moves the crash from forward to backward);
    pure-SDPA materializes a [B,NH,S,S] mask that blows past 80 GiB at
    S=16384. fa3 is ~1.75× faster than fa2 on our SWA shape and handles GQA
    natively. Class name kept as `_Gemma4SDPACoreAttention` to minimize the
    bridge diff vs. the previous SDPA path. `Gemma4FullAttn` (head_dim=512)
    cannot use fa{2,3} so it stays on F.scaled_dot_product_attention.

    Inputs follow the mcore SBHD convention (query/key/value SBHD;
    `attention_mask` is IGNORED — the dense single-sequence-per-row path is
    purely causal SWA, packed/varlen would need fa's varlen API).
    Returns: [S, B, NH_local * HD]
    """

    def __init__(self, num_attention_heads: int, num_query_groups: int,
                 head_dim: int, tp_size: int, sliding_window_left: int):
        super().__init__()
        self.tp_size = max(int(tp_size), 1)
        self.num_attention_heads = num_attention_heads // self.tp_size
        self.num_query_groups = max(num_query_groups // self.tp_size, 1)
        self.head_dim = head_dim
        self.sliding_window_left = int(sliding_window_left)
        # HF Gemma4 sliding-attn uses scaling=1.0 (Q is pre-scaled in q_proj),
        # NOT the textbook 1/sqrt(head_dim).
        self.scale = 1.0
        if _fa3_flash_attn_func is None and _fa2_flash_attn_func is None:
            raise RuntimeError(
                "_Gemma4SDPACoreAttention requires flash-attn 2 or 3 to be installed."
            )

    def forward(self, query, key, value, attention_mask,
                attn_mask_type=None, attention_bias=None,
                packed_seq_params=None, **kwargs):
        # mcore SBHD → fa BSHD
        S, B = query.shape[0], query.shape[1]
        q = query.transpose(0, 1).contiguous()  # [B, S, NH, HD]
        k = key.transpose(0, 1).contiguous()    # [B, S, NG, HD]
        v = value.transpose(0, 1).contiguous()  # [B, S, NG, HD]

        # fa handles GQA internally; window=(left,0) for causal SWA.
        window = (self.sliding_window_left, 0) if self.sliding_window_left >= 0 \
                 else (-1, -1)

        if _fa3_flash_attn_func is not None:
            # fa3 returns (out, softmax_lse) on some builds, or just out.
            res = _fa3_flash_attn_func(
                q, k, v,
                softmax_scale=self.scale,
                causal=True,
                window_size=window,
            )
            out = res[0] if isinstance(res, (tuple, list)) else res
        else:
            out = _fa2_flash_attn_func(
                q, k, v,
                dropout_p=0.0,
                softmax_scale=self.scale,
                causal=True,
                window_size=window,
            )  # [B, S, NH, HD]

        # BSHD → SBHD-flat for mcore's linear_proj
        out = out.transpose(0, 1).contiguous().view(S, B, -1)
        return out


class Gemma4SelfAttention(SelfAttention):
    """Replaces mcore SelfAttention for Gemma4 sliding-window layers.

    It dynamically sets the local kv_channels and num_query_groups, and
    embeds the post_attn_norm directly inside forward().
    """
    def __init__(self, config, submodules, layer_number, **kwargs):
        # Determine if this is a sliding layer from config.layer_types
        layer_idx = layer_number - 1
        hf_cfg = getattr(config, 'hf_config', None)
        if hf_cfg is not None and hasattr(hf_cfg, 'get_text_config'):
            hf_cfg = hf_cfg.get_text_config()

        layer_types = getattr(hf_cfg, 'layer_types', None) if hf_cfg else None
        # Default to sliding if not found (safer fallback)
        is_sliding = (layer_types[layer_idx] == 'sliding_attention') if layer_types else True

        # Keep original config values to restore later
        orig_kv_channels = config.kv_channels
        orig_num_query_groups = config.num_query_groups

        # For sliding layers, use local values; for full layers, use global values
        # Since this module is ONLY used for SWA in our current bridge setup (Full layers
        # use Gemma4FullAttn), we mostly expect is_sliding to be True.
        # But we implement the general pattern from PR #15 here.
        if is_sliding:
            # We already configured parser.py to set config.kv_channels to local head dim
            pass
        else:
            global_head_dim = getattr(hf_cfg, 'global_head_dim', 512) if hf_cfg else 512
            global_kv_heads = getattr(hf_cfg, 'num_global_key_value_heads', 2) if hf_cfg else 2
            config.kv_channels = global_head_dim
            config.num_query_groups = global_kv_heads

        super().__init__(config, submodules, layer_number, **kwargs)

        # Restore original config
        config.kv_channels = orig_kv_channels
        config.num_query_groups = orig_num_query_groups



    def _apply_v_norm(self, v: torch.Tensor) -> torch.Tensor:
        # No-scale RMSNorm on V (Gemma4 with_scale=False). Use F.rms_norm with
        # weight=None and explicit fp32 upcast for numerical parity with HF.
        orig_dtype = v.dtype
        v_f = v.float()
        return F.rms_norm(v_f, (v_f.shape[-1],), None, self.config.layernorm_epsilon).to(orig_dtype)

    def get_query_key_value_tensors(self, hidden_states, key_value_states=None, output_gate=False, split_qkv=True):
        result = super().get_query_key_value_tensors(hidden_states, key_value_states, output_gate, split_qkv)
        if isinstance(result, tuple) and len(result) >= 3:
            q, k, v = result[0], result[1], result[2]
            return (q, k, self._apply_v_norm(v)) + result[3:]
        return result



# ── Global-layer SelfAttention stub ────────────────────────────────────────────

class _GlobalAttnStub(nn.Module):
    """Lightweight replacement for mcore SelfAttention on global layers.

    Background
    ----------
    mcore TransformerLayer.__init__ creates a full SelfAttention on every layer
    (configured for sliding-window dimensions, head_dim=256). On global layers
    (idx % 6 == 5), our forward routes through Gemma4FullAttn (head_dim=512)
    and bypasses inner.self_attention entirely. Only ONE attribute is still
    needed: `inner.self_attention.linear_qkv.layer_norm_weight`, used by
    Gemma4FullAttn forward to apply input RMSNorm.

    This stub preserves that attribute path while dropping the rest:
        - linear_qkv.weight             [3072, 2816] bf16  ≈ 17 MB
        - linear_proj.weight            [2816, 2048] bf16  ≈ 11 MB
        - q_layernorm.weight            [256] bf16
        - k_layernorm.weight            [256] bf16
    Per global layer ≈ 28 MB bf16 weight saved. With 5 global layers:
        - bf16 weights: ~140 MB
        - optimizer state (fp32 main_param + m + v, distributed):
          (~6× weight size, sharded over expt_dp_group): tens of MB per rank.

    Compared to the freeze-only approach (Phase 2), this also reclaims the
    bf16 weight buffer + fp32 main_grad buffer (which freeze does not, since
    DDP allocates main_grad on every parameter regardless of requires_grad).

    The stub is used ONLY for global layers; sliding-window layers continue
    to use the full mcore SelfAttention as before.
    """

    class _LayerNormHolder(nn.Module):
        """Container exposing only `layer_norm_weight`, mimicking
        TELayerNormColumnParallelLinear's attribute layout."""

        def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
            super().__init__()
            self.layer_norm_weight = nn.Parameter(torch.ones(hidden_size, dtype=dtype))
            self.eps = eps

    def __init__(self, hidden_size: int, eps: float, dtype: torch.dtype):
        super().__init__()
        # Expose `linear_qkv.layer_norm_weight` as the only stored parameter.
        self.linear_qkv = self._LayerNormHolder(hidden_size, eps, dtype)

    def forward(self, *args, **kwargs):  # pragma: no cover -- never called
        raise RuntimeError(
            "_GlobalAttnStub.forward should never be called on global layers. "
            "Gemma4TransformerLayer routes through self.full_attn instead.")


# ── Full-attention head_dim=512 attention module ──────────────────────────────

class Gemma4FullAttn(nn.Module):
    """Replaces mcore SelfAttention for Gemma4 global layers (every 6th, idx%6==5).

    HF global layer attention:
      - num_heads=16, head_dim=512  (q)
      - num_kv_groups=2, head_dim=512  (k, k_eq_v so v=k, tiled to 16 heads)
      - q_norm / k_norm with hidden_size=512
      - RoPE: uses full_attention_inv_freq (shape=[256]) → cos/sin [B,S,512]
      - o_proj: [hidden, 16*512]

    TP/SP awareness:
      - When sequence_parallel=True the input arriving at forward() is [S/TP, B, H].
        We must all-gather across the TP group before projecting and reduce-scatter
        the output after o_proj so the residual stream stays [S/TP, B, H].
      - q_proj / k_proj are column-parallel (split along dim-0); each TP rank holds
        num_heads_per_rank heads (or kv_groups_per_rank KV groups for k_proj).
      - o_proj is row-parallel (split along dim-1); each TP rank holds
        num_heads_per_rank heads worth of input columns.
      - The TP group is inferred from megatron.core.parallel_state at forward time.
    """

    def __init__(self, hidden_size: int, num_heads: int = 16, num_kv_groups: int = 2,
                 head_dim: int = 512, eps: float = 1e-6,
                 tp_size: int = 1, sequence_parallel: bool = False,
                 mcore_config=None):
        super().__init__()
        self.num_heads        = num_heads
        self.num_kv_groups    = num_kv_groups
        self.head_dim         = head_dim
        self.hidden_size      = hidden_size
        self.tp_size          = tp_size
        self.sequence_parallel = sequence_parallel
        # Per-rank head counts (column-parallel split)
        # Q: always divisible by tp_size (16 heads, tp=4 → 4 heads/rank)
        assert num_heads % tp_size == 0, f"num_heads={num_heads} not divisible by tp_size={tp_size}"
        self.num_heads_rank = num_heads // tp_size

        # KV: Gemma4 global attention uses num_kv_groups=2 while tp_size may be 4.
        # When num_kv_groups < tp_size, each rank still needs the *full* KV (all groups)
        # to compute attention for its Q subset.  This replicates the same strategy
        # mcore uses for GQA with tp > num_kv_heads: every rank holds ALL kv groups.
        if num_kv_groups >= tp_size:
            assert num_kv_groups % tp_size == 0
            self.num_kv_rank = num_kv_groups // tp_size
            self._kv_tp_split = True   # k_proj weight is TP-split along dim 0
        else:
            # num_kv_groups < tp_size: replicate kv across ranks
            self.num_kv_rank = num_kv_groups
            self._kv_tp_split = False  # k_proj weight is replicated (NOT split)

        q_out_full = num_heads * head_dim          # full output size (before TP split)
        k_out_rank = self.num_kv_rank * head_dim   # per-rank KV output

        # mcore parallel linears integrate with mcore DDP / distributed_optimizer
        # (overlap_grad_reduce, fp32 main_grad bucket, etc). We need two non-default
        # config tweaks for the QKV/O linears:
        #   1. sequence_parallel=False — we manually all-gather before QKV and
        #      reduce-scatter after o_proj (SDPA needs full sequence). The mcore
        #      linears must NOT also do SP communication, or we'd double-gather.
        #   2. gradient_accumulation_fusion=False — TE's fused wgrad kernel writes
        #      directly to main_grad and bypasses PyTorch's AccumulateGrad hook,
        #      which prevents register_grad_ready() from firing under
        #      overlap_grad_reduce. Standard autograd path keeps the hook live;
        #      the perf cost is negligible (5 / 30 layers).
        _no_init = lambda w: w  # skip init — weights loaded from HF checkpoint
        if mcore_config is not None:
            _fa_config = copy.copy(mcore_config)
            _fa_config.sequence_parallel = False
            _fa_config.gradient_accumulation_fusion = False

            # q_proj column-parallel; disable_grad_reduce=True because the manual
            # SP gather's backward already does the dgrad reduce-scatter.
            self.q_proj = ColumnParallelLinear(
                hidden_size, q_out_full,
                config=_fa_config, init_method=_no_init, bias=False,
                gather_output=False, disable_grad_reduce=True,
            )
            # o_proj row-parallel. SP=False on _fa_config means o_proj returns
            # the full [S, B, H] tensor; we reduce-scatter manually in forward.
            self.o_proj = RowParallelLinear(
                q_out_full, hidden_size,
                config=_fa_config, init_method=_no_init, bias=False,
                input_is_parallel=True, skip_bias_add=True,
            )
        else:
            # Fallback for non-mcore contexts (unit tests, CPU inference)
            q_out_rank = self.num_heads_rank * head_dim
            self.q_proj = nn.Linear(hidden_size, q_out_rank, bias=False)
            self.o_proj = nn.Linear(q_out_rank, hidden_size, bias=False)

        # k_proj has two regimes:
        #   - num_kv_groups >= tp_size: ColumnParallelLinear, TP splits the kv heads
        #   - num_kv_groups <  tp_size: plain nn.Linear, each rank holds full kv
        #     (matches the strategy mcore SelfAttention uses for GQA with tp >
        #     num_kv_heads — replicated rather than split).
        if self._kv_tp_split and mcore_config is not None:
            k_out_full = num_kv_groups * head_dim
            self.k_proj = ColumnParallelLinear(
                hidden_size, k_out_full,
                config=_fa_config, init_method=_no_init, bias=False,
                gather_output=False, disable_grad_reduce=True,
            )
        else:
            self.k_proj = nn.Linear(hidden_size, k_out_rank, bias=False)

        self.q_norm  = Gemma4RMSNorm(head_dim, eps=eps)
        self.k_norm  = Gemma4RMSNorm(head_dim, eps=eps)
        # full_attention_inv_freq: shape [head_dim//2] = [256]
        # Loaded from HF safetensors in _load_extra_weights.
        # Stored as a buffer so .to(device) moves it but .to(dtype) is controlled separately.
        self.register_buffer('inv_freq', torch.ones(head_dim // 2), persistent=True)

    def _apply_rope(self, q: torch.Tensor, k: torch.Tensor,
                    position_ids: torch.Tensor) -> tuple:
        """Apply rotary positional embedding to q and k.

        Implementation note
        -------------------
        Uses mcore's `_apply_rotary_pos_emb_bshd` utility (and its `_rotate_half`)
        to keep Gemma4 RoPE on the same code path as the rest of mcore — this
        gives us free access to fused TE kernels when `apply_rope_fusion=True`,
        and keeps the rotation math in lock-step with mcore's evolution.

        Note that mcore's bshd variant expects `t` in [seq, ..., dim] layout
        with `freqs` broadcastable on the same first dim. Our caller supplies
        q/k as [B, S, nh, hd]; we transpose to [S, B, nh, hd] to feed mcore,
        then transpose back so the rest of forward is unchanged.

        For Gemma4 global layers, `inv_freq` has the back portion zeroed out
        (HF "proportional" RoPE with partial_rotary_factor=0.25 → only first
        128 of 512 dims rotate). That zero portion contributes cos=1, sin=0,
        i.e. identity rotation, so feeding the full 256-dim inv_freq through
        mcore's rope is numerically equivalent to the partial-rotary
        implementation.

        Args:
            q: [B, S, nh, hd]   — caller permutes from [S,B,nh,hd] before calling
            k: [B, S, nkv, hd]
            position_ids: [B, S]
        Returns:
            q, k with RoPE applied, same [B, S, *, hd] shapes
        """
        # Compute freqs from position_ids + inv_freq.
        # `inv` is fp32; freqs stay fp32 then cast to q.dtype inside mcore_apply_rope_bshd.
        inv = self.inv_freq.float()                            # [hd//2]
        pos = position_ids.float()                             # [B, S]
        freqs = pos.unsqueeze(-1) * inv.unsqueeze(0).unsqueeze(0)  # [B, S, hd//2]
        emb = torch.cat((freqs, freqs), dim=-1)                # [B, S, hd]

        # mcore expects [S, ..., dim] layout. Transpose B<->S, run, transpose back.
        # Shapes during call:
        #   q_sbnd: [S, B, nh, hd]   k_sbnd: [S, B, nkv, hd]
        #   freqs_sb1d: [S, B, 1, hd]
        q_sbnd = q.transpose(0, 1).contiguous()
        k_sbnd = k.transpose(0, 1).contiguous()
        freqs_sb1d = emb.transpose(0, 1).unsqueeze(2)  # [S, B, 1, hd]

        q_sbnd = mcore_apply_rope_bshd(q_sbnd, freqs_sb1d)
        k_sbnd = mcore_apply_rope_bshd(k_sbnd, freqs_sb1d)

        return q_sbnd.transpose(0, 1), k_sbnd.transpose(0, 1)

    def forward(self, normed_hidden: torch.Tensor,
                position_ids=None, attention_mask=None,
                v_norm_fn=None) -> torch.Tensor:
        """
        Args:
            normed_hidden: [S, B, H] or [S/TP, B, H] when sequence_parallel=True
                           (already passed through input_layernorm)
            position_ids:  [B, S] int64 (explicit) or read from _cached_position_ids
            attention_mask: [B, 1, S, S] bool (True=mask)
            v_norm_fn: callable for v_norm (no-scale RMSNorm on V)
        Returns:
            [S, B, H] or [S/TP, B, H] when sequence_parallel=True
        """
        _use_mcore_linear = isinstance(self.q_proj, ColumnParallelLinear)

        # SP: all-gather sequence dimension before attention. SDPA and the
        # full-S RoPE/attention_mask all need the complete sequence; the mcore
        # parallel linears are configured with sequence_parallel=False so they
        # don't double-gather.
        if self.sequence_parallel and self.tp_size > 1:
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
            normed_hidden = gather_from_sequence_parallel_region(normed_hidden)

        S, B, H = normed_hidden.shape

        # Resolve position_ids for this micro-batch.
        cached = getattr(self, '_cached_position_ids', None)
        if position_ids is None and cached is not None and cached.shape[-1] == S:
            position_ids = cached
        elif position_ids is None:
            position_ids = torch.arange(S, device=normed_hidden.device).unsqueeze(0).expand(B, S)
        nh  = self.num_heads_rank
        nkv = self.num_kv_rank
        hd  = self.head_dim

        # ── QKV ──────────────────────────────────────────────────────────────
        x = normed_hidden.reshape(S * B, H)
        if _use_mcore_linear:
            # ColumnParallelLinear returns (output, bias); bias=None for us
            q, _ = self.q_proj(x)     # [S*B, nh*hd]  (per-rank)
            k, _ = self.k_proj(x)     # [S*B, nkv*hd]
        else:
            q = self.q_proj(x)
            k = self.k_proj(x)
        q = q.reshape(S, B, nh, hd)
        k = k.reshape(S, B, nkv, hd)
        v = k.clone()  # k_eq_v

        # ── q/k norm ─────────────────────────────────────────────────────────
        q = self.q_norm(q)
        k = self.k_norm(k)

        # ── v_norm ───────────────────────────────────────────────────────────
        if v_norm_fn is not None:
            v = v_norm_fn(v)

        # ── Permute to [B, S, nh/nkv, hd] for RoPE and tiling ────────────────
        q = q.permute(1, 0, 2, 3)   # [B, S, nh, hd]
        k = k.permute(1, 0, 2, 3)   # [B, S, nkv, hd]
        v = v.permute(1, 0, 2, 3)   # [B, S, nkv, hd]

        # ── RoPE (HF-compatible, uses self.inv_freq) ──────────────────────────
        if position_ids is not None:
            q, k = self._apply_rope(q, k, position_ids)

        # ── Tile k/v from nkv groups to nh heads ─────────────────────────────
        tile = nh // nkv
        k = k.repeat_interleave(tile, dim=2)   # [B, S, nh, hd]
        v = v.repeat_interleave(tile, dim=2)   # [B, S, nh, hd]

        # ── Attention: [B, S, nh, hd] → [B, nh, S, hd] ──────────────────────
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)

        attn_bias = None
        if attention_mask is not None:
            if attention_mask.dim() == 4 and attention_mask.shape[0] == 1 and B > 1:
                attention_mask = attention_mask.expand(B, -1, -1, -1)
            attn_bias = torch.zeros_like(attention_mask, dtype=q.dtype)
            attn_bias = attn_bias.masked_fill(attention_mask, float('-inf'))

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_bias, scale=1.0)  # HF global layers use scaling=1.0

        # ── Output: [B, nh, S, hd] → [S, B, nh*hd] ──────────────────────────
        attn_out = attn_out.permute(2, 0, 1, 3).reshape(S, B, nh * hd)

        if _use_mcore_linear:
            # RowParallelLinear with SP=False does all-reduce internally → [S, B, H].
            # We then need to reduce-scatter manually if sequence_parallel is on.
            out, _ = self.o_proj(attn_out)
            if self.sequence_parallel and self.tp_size > 1:
                from megatron.core.tensor_parallel.mappings import reduce_scatter_to_sequence_parallel_region
                out = reduce_scatter_to_sequence_parallel_region(out)
        else:
            out = self.o_proj(attn_out)  # [S, B, H_full] — each rank produces partial sum
            # ── TP: all-reduce partial sums (row-parallel output) ─────────────
            if self.tp_size > 1:
                if self.sequence_parallel:
                    from megatron.core.tensor_parallel.mappings import reduce_scatter_to_sequence_parallel_region
                    out = reduce_scatter_to_sequence_parallel_region(out)
                else:
                    import torch.distributed as dist
                    from megatron.core import parallel_state as mpu
                    dist.all_reduce(out, group=mpu.get_tensor_model_parallel_group())

        return out



# ── Gemma4 MLP (Dense Branch) ────────────────────────────────────────────────

class Gemma4MLP(MLP):
    """Replaces mcore MLP for Gemma4 dense FFN path.
    
    Handles the double-wide FFN logic for KV-shared layers and integrates
    the post-MLP RMSNorm directly.
    """
    def __init__(self, config, submodules, *, layer_number, **kwargs):
        hf_cfg = getattr(config, 'hf_config', None)
        if hf_cfg is not None and hasattr(hf_cfg, 'get_text_config'):
            hf_cfg = hf_cfg.get_text_config()

        num_kv_shared_layers = getattr(hf_cfg, 'num_kv_shared_layers', 0) if hf_cfg else 0
        use_double_wide_mlp = getattr(hf_cfg, 'use_double_wide_mlp', False) if hf_cfg else False
        
        first_kv_shared_layer_idx = config.num_layers - num_kv_shared_layers
        is_kv_shared_layer = layer_number - 1 >= first_kv_shared_layer_idx > 0

        orig_ffn_hidden_size = config.ffn_hidden_size
        if use_double_wide_mlp and is_kv_shared_layer:
            config.ffn_hidden_size = orig_ffn_hidden_size * 2
            
        super().__init__(config, submodules, layer_number=layer_number, **kwargs)
        
        config.ffn_hidden_size = orig_ffn_hidden_size
        
        # In PR #15 this is called post_mlp_layernorm, we will use it instead
        # of the TransformerLayer's post_ffn_norm_1
        self.post_mlp_layernorm = Gemma4RMSNorm(config.hidden_size, eps=config.layernorm_epsilon)

    def forward(self, hidden_states):
        output, bias = super().forward(hidden_states)
        if bias is not None:
            output = output + bias
            bias = None
        output = self.post_mlp_layernorm(output)
        return output, bias


# ── Custom TransformerLayer with post-norm, MoE branch, and layer_scalar ────

class Gemma4TransformerLayer(nn.Module):
    """Wrapper adding Gemma4's full layer semantics on top of a standard mcore TransformerLayer.

    Reproduces HF Gemma4TextDecoderLayer.forward exactly:
      residual = x
      x = input_norm(x); x = attn(x); x = post_attn_norm(x); x = residual + x
      residual = x
      dense = mlp(pre_ffn_norm(x))
      dense_normed = post_ffn_norm_1(dense)
      moe_input  = pre_ffn_norm_2(residual.reshape(-1, H))
      moe_out    = experts(moe_input, top_k_index, top_k_weights)
      moe_normed = post_ffn_norm_2(moe_out.reshape(residual.shape))
      combined   = dense_normed + moe_normed
      x = post_ffn_norm(combined)
      x = residual + x
      x = x * layer_scalar

    For global-attention layers (layer_idx % 6 == 5):
      Uses Gemma4FullAttn (head_dim=512, num_kv_groups=2) instead of mcore SelfAttention.

    Parameters:
      post_attn_norm    — RMSNorm on attn output before residual add
      post_ffn_norm     — RMSNorm on combined (dense+moe) before residual add
      post_ffn_norm_1   — RMSNorm on dense mlp output
      post_ffn_norm_2   — RMSNorm on moe output
      pre_ffn_norm_2    — RMSNorm on residual before expert dispatch
      router            — Gemma4Router
      experts           — Gemma4Experts
      layer_scalar      — per-layer scalar parameter
      full_attn         — Gemma4FullAttn (only for global layers)
    """

    # Global attention layers: those where layer_idx % 6 == 5
    # (0-indexed: layers 5, 11, 17, 23, 29)
    FULL_ATTN_PERIOD = 6

    def __init__(self, inner_layer: nn.Module, hidden_size: int, num_experts: int,
                 moe_intermediate_size: int, top_k: int, layer_idx: int = 0,
                 eps: float = 1e-6, tp_size: int = 1, sequence_parallel: bool = False,
                 ep_size: int = 1, ep_rank: int = 0,
                 mcore_config=None, pg_collection=None):
        super().__init__()
        self._inner = inner_layer
        self.post_ffn_norm      = Gemma4RMSNorm(hidden_size, eps=eps)
        # Note: post_attn_norm and post_ffn_norm_1 (as post_mlp_layernorm) are handled by Gemma4SelfAttention and Gemma4MLP
        self.post_ffn_norm_2    = Gemma4RMSNorm(hidden_size, eps=eps)
        self.pre_ffn_norm_2     = Gemma4RMSNorm(hidden_size, eps=eps)
        
        self.router             = Gemma4Router(hidden_size, num_experts, top_k, eps=eps)
        self.layer_scalar       = nn.Parameter(torch.ones(1))
        self._v_norm_eps        = eps
        self._layer_idx         = layer_idx
        self._num_experts       = num_experts
        self._top_k             = top_k
        self._ep_size           = ep_size
        self._ep_rank           = ep_rank

        # Dynamically inject Gemma4SelfAttention and Gemma4MLP behavior
        self.is_full_attn = (layer_idx % self.FULL_ATTN_PERIOD == self.FULL_ATTN_PERIOD - 1)

        # Add post_attn_norm for ALL layers (sliding and full)
        self.post_attn_norm = Gemma4RMSNorm(hidden_size, eps=eps)

        if hasattr(inner_layer, 'self_attention'):
            orig_attn = inner_layer.self_attention
            if not self.is_full_attn and not isinstance(orig_attn, Gemma4SelfAttention):
                orig_attn.__class__ = Gemma4SelfAttention

            # Replace TE core_attention with fa3/fa2 on SWA layers (cuDNN's
            # SWA kernel is unstable at S=16384; fa is faster anyway). The
            # class-swap above did NOT call __init__, so we override here.
            if not self.is_full_attn and isinstance(orig_attn, Gemma4SelfAttention):
                _cfg = orig_attn.config
                _ws = getattr(_cfg, 'window_size', None)
                _sw_left = int(_ws[0]) if isinstance(_ws, tuple) and len(_ws) == 2 else -1
                # super().__init__ ran at construction, so num_attention_heads /
                # num_query_groups already account for TP; head_dim is in kv_channels.
                orig_attn.core_attention = _Gemma4SDPACoreAttention(
                    num_attention_heads=orig_attn.num_attention_heads_per_partition,
                    num_query_groups=orig_attn.num_query_groups_per_partition,
                    head_dim=_cfg.kv_channels,
                    tp_size=1,  # already partitioned
                    sliding_window_left=_sw_left,
                )

        if hasattr(inner_layer, 'mlp'):
            orig_mlp = inner_layer.mlp
            if not isinstance(orig_mlp, Gemma4MLP):
                orig_mlp.__class__ = Gemma4MLP
                orig_mlp.post_mlp_layernorm = Gemma4RMSNorm(hidden_size, eps=eps)

        # EP: each rank holds num_experts / ep_size local experts
        assert num_experts % ep_size == 0, \
            f"num_experts={num_experts} must be divisible by ep_size={ep_size}"
        self._num_local_experts = num_experts // ep_size
        # Global expert indices owned by this rank
        self._local_expert_indices = list(range(
            ep_rank * self._num_local_experts,
            (ep_rank + 1) * self._num_local_experts))
        # Determine expert dtype from mcore config (defaults to bf16 for training).
        params_dtype = getattr(mcore_config, 'params_dtype', torch.bfloat16) if mcore_config is not None else torch.bfloat16
        self.experts = Gemma4Experts(
            self._num_local_experts, hidden_size, moe_intermediate_size,
            params_dtype=params_dtype)

        # AlltoAll token dispatcher (EP mode)
        # When ep_size=1 we still use the dispatcher so code paths are unified;
        # the all-to-all degenerates to a no-op.
        if mcore_config is not None:
            from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
            # MoEAlltoAllTokenDispatcher requires config.num_moe_experts to be non-None.
            # We do NOT expose num_moe_experts in mcore TransformerConfig (to avoid mcore
            # building its own MoELayer), so we patch a shallow copy here.
            disp_config = copy.copy(mcore_config)
            disp_config.num_moe_experts = num_experts
            disp_config.moe_router_topk = top_k
            # Disable features we don't use to keep the dispatcher lean
            disp_config.moe_pad_expert_input_to_capacity = False
            disp_config.moe_expert_capacity_factor       = None
            disp_config.moe_shared_expert_overlap        = False
            disp_config.moe_permute_fusion               = False
            disp_config.moe_router_padding_for_quantization = False
            self._dispatcher = MoEAlltoAllTokenDispatcher(
                num_local_experts=self._num_local_experts,
                local_expert_indices=self._local_expert_indices,
                config=disp_config,
                pg_collection=pg_collection,
            )
        else:
            self._dispatcher = None   # fallback: local-only (ep_size==1 without mcore config)

        # For global attention layers (idx % 6 == 5), add a full-attn module
        # with head_dim=512.  For sliding layers, the standard mcore SelfAttention
        # is repurposed via Gemma4SelfAttention (head_dim=256).  is_full_attn was
        # already set above before MoE wiring; do NOT re-assign here.
        if self.is_full_attn:
            # Pull the global-attention shape from hf_config (no hard-coding).
            hf_text_cfg = mcore_config.hf_config.get_text_config() if (
                mcore_config is not None and hasattr(mcore_config, 'hf_config')
            ) else None
            global_head_dim = getattr(hf_text_cfg, 'global_head_dim', 512) if hf_text_cfg else 512
            global_kv_groups = getattr(hf_text_cfg, 'num_global_key_value_heads', 2) if hf_text_cfg else 2
            num_attn_heads = getattr(hf_text_cfg, 'num_attention_heads', 16) if hf_text_cfg else 16
            self.full_attn = Gemma4FullAttn(
                hidden_size=hidden_size,
                num_heads=num_attn_heads,
                num_kv_groups=global_kv_groups,
                head_dim=global_head_dim,
                eps=eps,
                tp_size=tp_size,
                sequence_parallel=sequence_parallel,
                mcore_config=mcore_config,
            )

            # Replace inner.self_attention with a lightweight stub on global
            # layers. The mcore SelfAttention created by TransformerLayer holds
            # 5 parameters configured for sliding-attention dims (head_dim=256),
            # but on global layers forward routes through self.full_attn
            # (head_dim=512). Only `linear_qkv.layer_norm_weight` is borrowed
            # from inner.self_attention (for input RMSNorm in Gemma4FullAttn);
            # the other 4 are dead. _GlobalAttnStub exposes just that one
            # weight — see its docstring for the full memory accounting and
            # the overlap_grad_reduce correctness argument.
            params_dtype_inner = getattr(mcore_config, 'params_dtype', torch.bfloat16) \
                if mcore_config is not None else torch.bfloat16
            inner_layer.self_attention = _GlobalAttnStub(
                hidden_size=hidden_size, eps=eps, dtype=params_dtype_inner,
            )
        else:
            self.full_attn = None

    def _v_norm(self, v: torch.Tensor) -> torch.Tensor:
        """RMSNorm on V without learnable scale (Gemma4 with_scale=False).

        Used by the full-attention branch; the SWA branch delegates to
        Gemma4SelfAttention._apply_v_norm which has identical semantics.
        """
        # F.rms_norm with weight=None implements unscaled RMSNorm.
        # Explicit fp32 upcast for numerical parity with HF reference impl.
        orig_dtype = v.dtype
        v_f = v.float()
        return F.rms_norm(v_f, (v_f.shape[-1],), None, self._v_norm_eps).to(orig_dtype)

    def forward(self, hidden_states, **kwargs):
        """Full Gemma4 layer forward (dense MLP + MoE branch)."""
        inner = self._inner
        orig_dtype = hidden_states.dtype

        # ── Step 1: Attention ─────────────────────────────────────────────────
        if not self.is_full_attn:
            # SWA path: manually call self_attention to control residual add timing
            residual = hidden_states

            # Input norm
            input_layernorm_output = inner.input_layernorm(hidden_states)

            # Self attention
            attention_output_with_bias = inner.self_attention(
                input_layernorm_output,
                attention_mask=kwargs.get('attention_mask'),
                key_value_states=kwargs.get('key_value_states'),
                inference_params=kwargs.get('inference_params'),
                rotary_pos_emb=kwargs.get('rotary_pos_emb'),
            )

            # Extract attention output (may be tuple with bias)
            if isinstance(attention_output_with_bias, tuple):
                attention_output = attention_output_with_bias[0]
                bias = attention_output_with_bias[1]
            else:
                attention_output = attention_output_with_bias
                bias = None

            # Apply bias if present
            if bias is not None:
                attention_output = attention_output + bias

            # Post-attention norm BEFORE residual add (Gemma4 pattern)
            attention_output = self.post_attn_norm(attention_output)

            # Residual add
            hidden_states = residual + attention_output
            context = None
        else:
            # Full-attn path
            context = None
            residual_pre_attn = hidden_states

            ln_w = inner.self_attention.linear_qkv.layer_norm_weight
            eps  = inner.config.layernorm_epsilon
            normed = F.rms_norm(hidden_states, (hidden_states.shape[-1],), ln_w, eps)

            attention_mask = kwargs.get('attention_mask', None)
            position_ids   = kwargs.get('position_ids', None)

            # v_norm_fn is passed because Gemma4FullAttn calls it manually
            attn_out = self.full_attn(
                normed_hidden=normed,
                position_ids=position_ids,
                attention_mask=attention_mask,
                v_norm_fn=self._v_norm,
            )

            # Post-attention norm BEFORE residual add (Gemma4 pattern).
            # On global layers `inner.self_attention` is a `_GlobalAttnStub` —
            # the only thing it supplies is `linear_qkv.layer_norm_weight`
            # (used above for the input RMSNorm).
            hidden_states = residual_pre_attn + self.post_attn_norm(attn_out)

        residual = hidden_states
        S, B, H = residual.shape

        # ── Step 2: Dense MLP branch ────────────────────────────────────────────
        # inner.mlp is Gemma4MLP and applies post_mlp_layernorm internally.
        pre_mlp_normed = inner._forward_pre_mlp_layernorm(hidden_states)
        mlp_out_with_bias = inner.mlp(pre_mlp_normed)
        dense_out = mlp_out_with_bias[0] if isinstance(mlp_out_with_bias, (list, tuple)) else mlp_out_with_bias

        # ── Step 3: MoE branch (EP-aware) ──────────────────────────────────────
        # Router runs on local tokens (S*B tokens on this rank, S/TP in SP mode).
        res_flat  = residual.reshape(S * B, H)                 # [T, H]
        moe_input = self.pre_ffn_norm_2(res_flat)              # [T, H]

        # Router: produces top-k indices and weights
        _, top_k_weights, top_k_index = self.router(res_flat)  # [T,K], [T,K]
        T = res_flat.shape[0]
        E = self._num_experts
        K = self._top_k

        # Convert top-k output to routing_map [T, E] bool + probs [T, E] float
        # (format expected by MoEAlltoAllTokenDispatcher.dispatch_preprocess)
        routing_map = torch.zeros(T, E, dtype=torch.bool, device=res_flat.device)
        probs_full  = torch.zeros(T, E, dtype=torch.float32, device=res_flat.device)
        routing_map.scatter_(1, top_k_index, True)
        probs_full.scatter_(1, top_k_index, top_k_weights.float())

        if self._dispatcher is not None:
            # ── EP all-to-all dispatch ──────────────────────────────────────────
            # preprocess: local permutation + metadata
            perm_tokens, perm_probs = self._dispatcher.dispatch_preprocess(
                moe_input, routing_map, probs_full)
            # all-to-all: send tokens to their expert's rank
            global_tokens, global_probs = self._dispatcher.token_dispatch(
                perm_tokens, perm_probs)
            # postprocess: sort tokens by local expert
            local_tokens, tokens_per_expert, local_probs = \
                self._dispatcher.dispatch_postprocess(global_tokens, global_probs)
            # local expert computation
            expert_out = self.experts(local_tokens, tokens_per_expert, local_probs)
            # combine preprocess: unsort + optional reduce-scatter (TP)
            expert_out = self._dispatcher.combine_preprocess(expert_out)
            # all-to-all: gather results back
            expert_out = self._dispatcher.token_combine(expert_out)
            # combine postprocess: unpermute → [T, H]
            moe_out = self._dispatcher.combine_postprocess(expert_out)   # [T, H]
        else:
            # Fallback path (no dispatcher): used only when mcore_config is None
            # (unit tests / CPU inference). Drives expert computation directly
            # via the per-expert weight views exposed by Gemma4Experts.
            moe_out = torch.zeros_like(moe_input)
            for local_e in range(self._num_local_experts):
                global_e = self._local_expert_indices[local_e]
                mask = routing_map[:, global_e]                 # [T] bool
                if not mask.any():
                    continue
                tok_idx = mask.nonzero(as_tuple=True)[0]
                toks   = moe_input[tok_idx]
                w      = probs_full[tok_idx, global_e].unsqueeze(-1)
                gu = self.experts.gate_up_proj[local_e]         # [2I, H]
                dn = self.experts.down_proj[local_e]            # [H, I]
                gate, up = F.linear(toks, gu).chunk(2, dim=-1)
                h = F.gelu(gate, approximate='tanh') * up
                h = F.linear(h, dn) * w
                moe_out.index_add_(0, tok_idx, h.to(moe_out.dtype))

        moe_out = moe_out.reshape(S, B, H)

        # ── Step 4: Combine branches + post norms + residual add ────────────────
        combined_norm = self.post_ffn_norm(dense_out + self.post_ffn_norm_2(moe_out))
        hidden_states = residual + combined_norm

        # ── Step 5: layer_scalar ────────────────────────────────────────────────
        hidden_states = hidden_states * self.layer_scalar.to(orig_dtype)
        return hidden_states, context

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._inner, name)


# ── Gemma4Bridge ─────────────────────────────────────────────────────────────

class Gemma4Bridge(GPTBridge):
    # ── Weight key prefixes ──────────────────────────────────────────────────
    hf_layers_prefix = 'model.language_model.layers'
    hf_embed_key = 'model.language_model.embed_tokens.weight'
    hf_final_layernorm_key = 'model.language_model.norm.weight'
    hf_lm_head_key = 'model.language_model.embed_tokens.weight'  # tied

    def _should_skip_hf_key(self, key: str) -> bool:
        return any(pat in key for pat in _SKIP_KEY_PREFIXES)

    def _all_gather_tp_weight(self, weight, tp_size, tp_group, gather_dim):
        """All-gather a TP-sharded weight across the TP group along gather_dim."""
        if tp_size <= 1:
            return weight
        bufs = [torch.empty_like(weight) for _ in range(tp_size)]
        dist.all_gather(bufs, weight, group=tp_group)
        return torch.cat(bufs, dim=gather_dim)

    def _set_layer_attn(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool):
        if not to_mcore and isinstance(mg_layer, Gemma4TransformerLayer) and mg_layer.is_full_attn:
            from megatron.core import parallel_state as mpu
            fa = mg_layer.full_attn
            tp_size = fa.tp_size
            tp_group = mpu.get_tensor_model_parallel_group()
            device = self._target_device
            out = {}
            # input_layernorm
            out['input_layernorm.weight'] = mg_layer._inner.self_attention.linear_qkv.layer_norm_weight.clone()
            # ColumnParallel (dim 0): q_proj, k_proj
            w = self._all_gather_tp_weight(fa.q_proj.weight, tp_size, tp_group, 0)
            out['self_attn.q_proj.weight'] = w.to(device) if device else w.clone()
            w = self._all_gather_tp_weight(fa.k_proj.weight, tp_size, tp_group, 0)
            out['self_attn.k_proj.weight'] = w.to(device) if device else w.clone()
            # RowParallel (dim 1): o_proj
            w = self._all_gather_tp_weight(fa.o_proj.weight, tp_size, tp_group, 1)
            out['self_attn.o_proj.weight'] = w.to(device) if device else w.clone()
            # Norm weights (replicated)
            out['self_attn.q_norm.weight'] = fa.q_norm.weight.clone()
            out['self_attn.k_norm.weight'] = fa.k_norm.weight.clone()
            return out
        return super()._set_layer_attn(mg_layer, hf_state_dict, layer_idx, to_mcore)

    def _set_layer_state(self, mg_layer, hf_state_dict, hf_prefix, layer_idx, to_mcore):
        res = super()._set_layer_state(mg_layer, hf_state_dict, hf_prefix, layer_idx, to_mcore)
        if not to_mcore and isinstance(mg_layer, Gemma4TransformerLayer):
            layer = mg_layer
            pfx = f'{hf_prefix}{layer_idx}.'
            for param, key in [
                    (layer.post_attn_norm.weight,       'post_attention_layernorm.weight'),
                    (layer.post_ffn_norm.weight,        'post_feedforward_layernorm.weight'),
                    (layer.post_ffn_norm_2.weight,      'post_feedforward_layernorm_2.weight'),
                    (layer.pre_ffn_norm_2.weight,       'pre_feedforward_layernorm_2.weight'),
                    (layer._inner.mlp.post_mlp_layernorm.weight, 'post_feedforward_layernorm_1.weight'),
                    (layer.layer_scalar,                'layer_scalar'),
                    (layer.router.scale,                'router.scale'),
                    (layer.router.per_expert_scale,     'router.per_expert_scale'),
                    (layer.router.proj.weight,          'router.proj.weight'),
            ]:
                # Always overwrite: base _set_layer_mlp exports
                # linear_fc1.layer_norm_weight as post_attention_layernorm
                # (pre-MLP norm, wrong for Gemma4). Our values are correct.
                res[pfx + key] = param.clone()
            # Experts: all-gather EP-sharded weights to full [E, out, in].
            # Use all_gather_into_tensor + move to CPU immediately to stay
            # within GPU memory budget (EP all-gather buffer is ~3 GB/layer).
            gu = layer.experts.gate_up_proj
            dn = layer.experts.down_proj
            if hasattr(gu, '__getitem__'):
                ep_size = layer._ep_size
                gu_local = torch.stack([gu[i] for i in range(len(gu))], dim=0)
                dn_local = torch.stack([dn[i] for i in range(len(dn))], dim=0)
                if ep_size > 1:
                    from megatron.core import parallel_state as mpu
                    ep_group = mpu.get_expert_model_parallel_group()
                    gu_full = torch.empty(
                        ep_size * gu_local.shape[0], *gu_local.shape[1:],
                        dtype=gu_local.dtype, device=gu_local.device)
                    dn_full = torch.empty(
                        ep_size * dn_local.shape[0], *dn_local.shape[1:],
                        dtype=dn_local.dtype, device=dn_local.device)
                    dist.all_gather_into_tensor(gu_full, gu_local, group=ep_group)
                    dist.all_gather_into_tensor(dn_full, dn_local, group=ep_group)
                    # Clone on CPU to free GPU buffer immediately
                    res[pfx + 'experts.gate_up_proj'] = gu_full.cpu().clone()
                    res[pfx + 'experts.down_proj']    = dn_full.cpu().clone()
                    del gu_full, dn_full
                else:
                    res[pfx + 'experts.gate_up_proj'] = gu_local.clone()
                    res[pfx + 'experts.down_proj']    = dn_local.clone()
        return res

    # ── Wrap each decoder layer with Gemma4TransformerLayer ──────────────────

    def _wrap_layers(self, mg_model):
        """Replace each TransformerLayer in the decoder with Gemma4TransformerLayer."""
        from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
        config = self.config
        hidden_size = config.hidden_size
        eps = config.layernorm_epsilon

        # Gemma4 has heterogeneous attention (25 SWA + 5 global) and on global
        # layers inner.self_attention is replaced with _GlobalAttnStub. This
        # gives different parameter layouts across layers, so we ask mcore's
        # dist_checkpointing to save each layer independently rather than
        # asserting a uniform layout. Same flag used by Qwen3-Next's mixed
        # attention / linear-attention architecture.
        config.hetereogenous_dist_checkpoint = True
        # MoE config from HF text config
        hf_cfg = getattr(config, 'hf_config', None)
        if hf_cfg is not None and hasattr(hf_cfg, 'get_text_config'):
            hf_cfg = hf_cfg.get_text_config()
        num_experts = getattr(hf_cfg, 'num_experts', 128) if hf_cfg else 128
        moe_intermediate_size = getattr(hf_cfg, 'moe_intermediate_size', 704) if hf_cfg else 704
        top_k = getattr(hf_cfg, 'top_k_experts', 8) if hf_cfg else 8

        # TP/SP settings for Gemma4FullAttn
        tp_size = getattr(config, 'tensor_model_parallel_size', 1)
        sequence_parallel = getattr(config, 'sequence_parallel', False)

        # EP settings for MoE dispatcher
        from megatron.core import parallel_state as mpu
        ep_size = mpu.get_expert_model_parallel_world_size()
        ep_rank = mpu.get_expert_model_parallel_rank()

        # pg_collection for MoEAlltoAllTokenDispatcher
        try:
            pg_collection = get_default_pg_collection()
        except Exception:
            pg_collection = None

        for i, layer in enumerate(mg_model.decoder.layers):
            if isinstance(layer, Gemma4TransformerLayer):
                continue
            wrapped = Gemma4TransformerLayer(
                layer, hidden_size, num_experts, moe_intermediate_size, top_k,
                layer_idx=i, eps=eps, tp_size=tp_size, sequence_parallel=sequence_parallel,
                ep_size=ep_size, ep_rank=ep_rank,
                mcore_config=config, pg_collection=pg_collection)
            mg_model.decoder.layers[i] = wrapped

    def _load_extra_weights(self, mg_model, hf_model_dir):
        """Load all extra Gemma4 weights: post norms, layer_scalar, router, experts."""
        from mcore_bridge.utils import SafetensorLazyLoader, unwrap_model

        with SafetensorLazyLoader(hf_model_dir) as loader:
            sd = loader.get_state_dict()

        # Compute full_attention_inv_freq via HF's RotaryEmbedding.
        # inv_freq is registered with persistent=False so it is absent from safetensors;
        # we must recompute it from the HF config.
        # Use self.config.hf_config (already in memory) instead of re-reading from disk.
        _full_inv_freq = None
        try:
            from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding
            _hf_cfg = getattr(self.config, 'hf_config', None)
            if _hf_cfg is not None and hasattr(_hf_cfg, 'get_text_config'):
                _hf_cfg = _hf_cfg.get_text_config()
            if _hf_cfg is not None:
                _rope = Gemma4TextRotaryEmbedding(_hf_cfg)
                _full_inv_freq = _rope.full_attention_inv_freq.clone().float()
        except Exception as e:
            print(f"[Gemma4Bridge] Warning: could not compute full_attention_inv_freq: {e}")

        layers = unwrap_model([mg_model])[0].decoder.layers
        for i, layer in enumerate(layers):
            if not isinstance(layer, Gemma4TransformerLayer):
                continue
            pfx = f'model.language_model.layers.{i}.'

            def _copy(param, key):
                if key in sd:
                    w = sd[key].load()
                    with torch.no_grad():
                        param.copy_(w)

            # Post norms
            _copy(layer.post_attn_norm.weight, pfx + 'post_attention_layernorm.weight')
                
            _copy(layer.post_ffn_norm.weight,    pfx + 'post_feedforward_layernorm.weight')
            _copy(layer._inner.mlp.post_mlp_layernorm.weight,  pfx + 'post_feedforward_layernorm_1.weight')
            _copy(layer.post_ffn_norm_2.weight,  pfx + 'post_feedforward_layernorm_2.weight')
            _copy(layer.pre_ffn_norm_2.weight,   pfx + 'pre_feedforward_layernorm_2.weight')

            # layer_scalar
            _copy(layer.layer_scalar, pfx + 'layer_scalar')

            # Router weights
            _copy(layer.router.scale,            pfx + 'router.scale')
            _copy(layer.router.per_expert_scale, pfx + 'router.per_expert_scale')
            _copy(layer.router.proj.weight,      pfx + 'router.proj.weight')
            _copy(layer.router.norm.weight,      pfx + 'router.norm.weight')

            # Experts weights (EP-aware: load only this rank's local expert slice)
            # HF layout: gate_up_proj [E, 2*I, H], down_proj [E, H, I]
            # This rank owns experts [ep_rank*num_local : (ep_rank+1)*num_local].
            ep_rank        = layer._ep_rank
            num_local      = layer._num_local_experts
            e_start        = ep_rank * num_local
            e_end          = e_start + num_local

            # gate_up_proj / down_proj are exposed by Gemma4Experts as
            # _StackedExpertView adaptors over te.GroupedLinear weight slots;
            # `.copy_(w_local)` unpacks the [num_local, ...] tensor into N
            # individual `weight{e}` tensors. fp32 → bf16 cast happens
            # implicitly via copy_().
            key_gu = pfx + 'experts.gate_up_proj'
            if key_gu in sd:
                w_full = sd[key_gu].load()           # [E, 2I, H] fp32 on CPU
                w_local = w_full[e_start:e_end].clone()
                layer.experts.gate_up_proj.copy_(w_local)
                del w_full, w_local

            key_dn = pfx + 'experts.down_proj'
            if key_dn in sd:
                w_full = sd[key_dn].load()           # [E, H, I] fp32 on CPU
                w_local = w_full[e_start:e_end].clone()
                layer.experts.down_proj.copy_(w_local)
                del w_full, w_local

            # Full-attn weights (global layers only, idx%6==5)
            if layer.is_full_attn:
                fa = layer.full_attn
                tp_sz   = fa.tp_size
                tp_rank = getattr(self, 'tp_rank', 0)

                def _copy_tp(param, key, tp_dim):
                    """Load weight and slice the TP rank's portion along tp_dim."""
                    if key not in sd:
                        return
                    w = sd[key].load()  # full weight on CPU
                    if tp_sz > 1:
                        w = w.chunk(tp_sz, dim=tp_dim)[tp_rank]
                    with torch.no_grad():
                        param.copy_(w)

                # q_proj: [num_heads*head_dim, hidden] → column-parallel, split dim 0
                _copy_tp(fa.q_proj.weight, pfx + 'self_attn.q_proj.weight', tp_dim=0)
                # k_proj: split strategy depends on num_kv_groups vs tp_size
                if fa._kv_tp_split:
                    # num_kv_groups >= tp_size: column-parallel split of kv heads
                    _copy_tp(fa.k_proj.weight, pfx + 'self_attn.k_proj.weight', tp_dim=0)
                else:
                    # num_kv_groups < tp_size: replicate full k_proj on every rank
                    _copy(fa.k_proj.weight, pfx + 'self_attn.k_proj.weight')
                # o_proj: [hidden, num_heads*head_dim] → row-parallel, split dim 1
                _copy_tp(fa.o_proj.weight, pfx + 'self_attn.o_proj.weight', tp_dim=1)
                # q_norm/k_norm: [512] — replicated (no TP split for layer norms)
                _copy(fa.q_norm.weight, pfx + 'self_attn.q_norm.weight')
                _copy(fa.k_norm.weight, pfx + 'self_attn.k_norm.weight')
                # Cast full_attn params to model dtype (bfloat16)
                params_dtype = next(mg_model.parameters()).dtype
                fa.to(dtype=params_dtype)
                # Load full_attention_inv_freq in float32 AFTER the dtype cast
                # (inv_freq must stay float32 for RoPE precision)
                if _full_inv_freq is not None:
                    # Replace the buffer with a fresh float32 tensor so precision is preserved
                    fa.register_buffer('inv_freq', _full_inv_freq.float().clone(), persistent=True)

    def load_weights(self, mg_models, hf_model_dir, **kwargs):
        """Override: wrap layers first, then load all weights."""
        from mcore_bridge.utils import unwrap_model
        models = unwrap_model(mg_models if isinstance(mg_models, list) else [mg_models])

        # 1. Wrap each TransformerLayer with Gemma4TransformerLayer
        for mg_model in models:
            self._wrap_layers(mg_model)

        # 2. Load standard weights (embed, layernorms, qkv, mlp, …)
        super().load_weights(mg_models, hf_model_dir, **kwargs)

        # 3. Load extra weights not covered by base class
        for mg_model in models:
            self._load_extra_weights(mg_model, hf_model_dir)

        # 5. Register embed_scale hook (Gemma4 scales embeddings by sqrt(hidden_size))
        for mg_model in models:
            self._register_embed_scale_hook(mg_model)

        # 6. Register logit softcapping hook
        for mg_model in models:
            self._register_softcap_hook(mg_model)

        # 7. Register position_ids cache hook for full-attn layers
        for mg_model in models:
            self._register_position_ids_hook(mg_model)

    # ── Position IDs cache for full-attn layers ──────────────────────────────
    # GPTModel.forward receives position_ids but doesn't pass it to TransformerLayer.
    # We hook GPTModel.forward to stash position_ids on a shared cache dict,
    # then each Gemma4FullAttn reads from it.

    _pos_ids_hook_attr = '_gemma4_pos_ids_hook'

    def _register_position_ids_hook(self, mg_model):
        from mcore_bridge.utils import unwrap_model
        # Collect all Gemma4FullAttn modules in this model
        full_attn_modules = [
            layer.full_attn
            for layer in unwrap_model([mg_model])[0].decoder.layers
            if isinstance(layer, Gemma4TransformerLayer) and layer.is_full_attn
        ]
        if not full_attn_modules:
            return

        old = getattr(mg_model, self._pos_ids_hook_attr, None)
        if old is not None:
            old.remove()

        def _pos_ids_pre_hook(module, args, kwargs):
            # GPTModel.forward(input_ids, position_ids, ...)
            # position_ids is the 2nd positional arg or a kwarg
            pos_ids = kwargs.get('position_ids', None)
            if pos_ids is None and len(args) >= 2:
                pos_ids = args[1]
            for fa in full_attn_modules:
                fa._cached_position_ids = pos_ids

        handle = mg_model.register_forward_pre_hook(_pos_ids_pre_hook, with_kwargs=True)
        setattr(mg_model, self._pos_ids_hook_attr, handle)

    # ── Embed scale (Gemma4 scales embeddings by sqrt(hidden_size)) ─────────

    _embed_scale_hook_attr = '_gemma4_embed_scale_hook'

    def _register_embed_scale_hook(self, mg_model):
        hidden_size = self.config.hidden_size
        scale = math.sqrt(hidden_size)
        embed = getattr(mg_model, 'embedding', None)
        if embed is None:
            return
        word_emb = getattr(embed, 'word_embeddings', None)
        if word_emb is None:
            return
        old = getattr(mg_model, self._embed_scale_hook_attr, None)
        if old is not None:
            old.remove()

        def _embed_scale_hook(module, inputs, output):
            return output * scale

        handle = word_emb.register_forward_hook(_embed_scale_hook)
        setattr(mg_model, self._embed_scale_hook_attr, handle)

    # ── Logit softcapping (final_logit_softcapping = 30.0) ───────────────────

    _softcap_hook_attr = '_gemma4_softcap_hook'

    def _register_softcap_hook(self, mg_model):
        softcap = 30.0
        output_layer = getattr(mg_model, 'output_layer', None)
        if output_layer is None:
            return
        old = getattr(mg_model, self._softcap_hook_attr, None)
        if old is not None:
            old.remove()

        def _hook(module, inputs, output):
            if isinstance(output, tuple):
                logits, bias = output
                return (torch.tanh(logits / softcap) * softcap, bias)
            return torch.tanh(output / softcap) * softcap

        handle = output_layer.register_forward_hook(_hook)
        setattr(mg_model, self._softcap_hook_attr, handle)

    # ── Attention: handle full-attn layers (k_eq_v, head_dim truncation) ─────

    def _set_attn_state(self, mg_attn, hf_state_dict, hf_prefix: str, layer_idx: int, to_mcore: bool):
        if to_mcore:
            stripped = self._remove_prefix(hf_state_dict, hf_prefix)
            is_full_attn = 'v_proj.weight' not in stripped and 'k_proj.weight' in stripped
            if is_full_attn:
                # Global-attention layer: q/k/o/q_norm/k_norm weights are loaded directly
                # into Gemma4FullAttn by _load_extra_weights.  inner.self_attention is never
                # used for these layers, so skip writing to linear_qkv entirely.
                # Return hf_state_dict unchanged so the caller's .update() succeeds.
                return hf_state_dict
        return super()._set_attn_state(mg_attn, hf_state_dict, hf_prefix, layer_idx, to_mcore)

    # ── MLP norm: pre_feedforward_layernorm → fc1.layer_norm_weight ──────────
    # Standard GPTBridge maps mlp.linear_fc1.layer_norm_weight ← post_attention_layernorm.weight
    # (which is the pre-MLP norm in typical LLaMA-style models).
    # Gemma4 renames it: the pre-MLP norm is called pre_feedforward_layernorm,
    # while post_attention_layernorm is the post-attn norm (loaded by _load_extra_weights).
    # We override _set_layer_mlp to use the correct HF key.

    def _set_layer_mlp(self, mg_layer, hf_state_dict, layer_idx: int, to_mcore: bool, is_mtp: bool = False):
        # Call super() which does the fc1/fc2 weight mapping
        result = super()._set_layer_mlp(mg_layer, hf_state_dict, layer_idx, to_mcore, is_mtp=is_mtp)
        # super() loaded fc1.layer_norm_weight ← post_attention_layernorm.weight (WRONG for gemma4)
        # Fix: load from pre_feedforward_layernorm.weight instead
        self._set_state_dict(mg_layer, 'mlp.linear_fc1.layer_norm_weight', hf_state_dict,
                             'pre_feedforward_layernorm.weight', to_mcore)
        return result

    def to_mcore(self, hf_state_dict, **kwargs):
        filtered = {k: v for k, v in hf_state_dict.items()
                    if not self._should_skip_hf_key(k)}
        return super().to_mcore(filtered, **kwargs)

    def to_hf(self, mcore_state_dict, **kwargs):
        hf_sd = super().to_hf(mcore_state_dict, **kwargs)
        return {k: v for k, v in hf_sd.items()
                if not self._should_skip_hf_key(k)}


register_model(ModelMeta(
    ModelType.gemma4,
    ['gemma4', 'gemma4_text'],
    bridge_cls=Gemma4Bridge,
))
