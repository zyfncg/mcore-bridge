# Copyright (c) ModelScope Contributors. All rights reserved.
#
# Megatron-Core bridge for Ministral-3-3B/8B/14B-2512
#
# Architecture notes:
#   - Dense LLM (no MoE, no MLA), GQA (32 attention heads, 8 KV heads)
#   - Wrapped in Mistral3ForConditionalGeneration (multimodal class with vision tower)
#   - Weight prefix: language_model.model.layers.N.* (not model.layers.N.*)
#   - RoPE: YaRN via rope_parameters nested dict (rope_theta/original_max inside)
#   - HF text_config.model_type = 'ministral3'
#   - Standard SwiGLU FFN, RMSNorm

from mcore_bridge.bridge import GPTBridge

from ..constant import ModelType
from ..register import ModelMeta, register_model


class Ministral3Bridge(GPTBridge):
    # Weight prefixes differ from the standard HF layout because the LLM is
    # wrapped inside Mistral3ForConditionalGeneration.
    hf_layers_prefix = 'language_model.model.layers'
    hf_embed_key = 'language_model.model.embed_tokens.weight'
    hf_final_layernorm_key = 'language_model.model.norm.weight'
    hf_lm_head_key = 'language_model.lm_head.weight'


register_model(ModelMeta(
    ModelType.ministral3,
    ['ministral3'],
    bridge_cls=Ministral3Bridge,
))
