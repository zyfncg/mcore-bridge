# Copyright (c) ModelScope Contributors. All rights reserved.
#
# Megatron-Core bridge for Mistral-Small-4-119B-2603
#
# Architecture notes:
#   - MoE with 128 experts, top-4, all 36 layers are MoE (first_k_dense_replace=0)
#   - MLA attention (same key names as DeepSeek: q_a_proj, kv_a_proj_with_mqa, etc.)
#   - Expert weights stored as fused gate_up_proj (grouped format, same as Llama4)
#   - Shared expert: mlp.shared_experts.{gate,up,down}_proj (separate projections)
#   - Weight prefix: language_model.model.layers.N.* (not model.layers.N.*)
#   - RoPE: YaRN with rope_interleave=True -> rotary_interleaved=True
#   - FP8 static quantization (activation_scale / weight_scale_inv handled by base class)

from mcore_bridge.bridge import GPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model


class Mistral4Bridge(GPTBridge):
    # Weight key prefixes differ from the standard HF layout
    hf_layers_prefix = 'language_model.model.layers'
    hf_embed_key = 'language_model.model.embed_tokens.weight'
    hf_final_layernorm_key = 'language_model.model.norm.weight'
    hf_lm_head_key = 'language_model.lm_head.weight'

    # Shared expert prefix used in mlp weight names
    hf_shared_expert_key = 'shared_experts'

    def _get_hf_experts_attr(self, is_mtp: bool = False):
        # Mistral-Small-4 experts use fused gate_up_proj (grouped), same layout as Llama4.
        # This controls the to_hf (export) path; the to_mcore path auto-detects from key names.
        return True, True

    def _get_need_transpose(self):
        # Fused grouped experts need transpose on export (same as Llama4 / gpt_oss)
        return True


register_model(ModelMeta(
    ModelType.mistral4,
    ['mistral4'],
    bridge_cls=Mistral4Bridge,
))
