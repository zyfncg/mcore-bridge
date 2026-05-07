# Copyright (c) ModelScope Contributors. All rights reserved.
from transformers import PretrainedConfig
from typing import Any, Dict

from mcore_bridge.utils import get_env_args

config_mapping = {
    'num_layers': ['num_hidden_layers'],
    'hidden_size': ['hidden_size'],
    'mlp_ffn_hidden_size': ['intermediate_size_mlp'],
    'ffn_hidden_size': ['intermediate_size'],
    'num_attention_heads': ['num_attention_heads'],
    'num_query_groups': ['num_key_value_heads'],
    'max_position_embeddings': ['max_position_embeddings'],
    'layernorm_epsilon': ['rms_norm_eps'],
    'rotary_base': ['rope_theta'],
    'padded_vocab_size': ['vocab_size'],
    'attention_dropout': ['attention_dropout'],
    'untie_embeddings_and_output_weights': ['tie_word_embeddings'],
    'swiglu': ['hidden_act'],
    'add_qkv_bias': ['attention_bias', 'qkv_bias', 'use_bias'],
    'add_bias_linear': ['mlp_bias'],
    'kv_channels': ['head_dim'],
    'hf_model_type': ['model_type'],
    # moe
    'moe_ffn_hidden_size': ['moe_intermediate_size'],
    'moe_shared_expert_intermediate_size': ['shared_expert_intermediate_size'],
    'moe_router_topk': ['num_experts_per_tok', 'moe_topk', 'moe_k'],
    'moe_router_num_groups': ['n_group'],
    'moe_router_group_topk': ['topk_group'],
    'num_moe_experts': ['num_experts', 'n_routed_experts', 'moe_num_experts', 'num_local_experts'],
    'moe_router_pre_softmax': ['norm_topk_prob'],
    # deepseek
    'q_lora_rank': ['q_lora_rank'],
    'kv_lora_rank': ['kv_lora_rank'],
    'moe_router_score_function': ['scoring_func'],
    'moe_router_bias_update_rate': ['aux_loss_alpha'],
    'qk_head_dim': ['qk_nope_head_dim'],
    'qk_pos_emb_head_dim': ['qk_rope_head_dim'],
    'v_head_dim': ['v_head_dim'],
    'moe_router_topk_scaling_factor': ['routed_scaling_factor'],
    'qk_layernorm': ['use_qk_norm'],
    # qwen3_next/qwen3_5
    'linear_attention_freq': ['full_attention_interval'],
    'linear_num_key_heads': ['linear_num_key_heads'],
    'linear_num_value_heads': ['linear_num_value_heads'],
    'linear_key_head_dim': ['linear_key_head_dim'],
    'linear_value_head_dim': ['linear_value_head_dim'],
    'linear_conv_kernel_dim': ['linear_conv_kernel_dim'],
    # dsa
    'dsa_indexer_n_heads': ['index_n_heads'],
    'dsa_indexer_head_dim': ['index_head_dim'],
    'dsa_indexer_topk': ['index_topk'],
    'dsa_indexer_rotary_interleaved': ['indexer_rope_interleave'],
    # mistral4 / rope_interleave
    'rotary_interleaved': ['rope_interleave'],
    # other
    'original_max_position_embeddings': ['original_max_position_embeddings'],
    'partial_rotary_factor': ['partial_rotary_factor'],
    'first_k_dense_replace': ['first_k_dense_replace', 'moe_layer_start_index'],
    'n_shared_experts': ['n_shared_experts', 'num_shared_expert', 'moe_num_shared_experts'],
    'window_size': ['sliding_window'],
    'layer_types': ['layer_types'],
    'interleave_moe_layer_step': ['interleave_moe_layer_step'],
}


def _convert_config(config, _internal_call=False) -> Dict[str, Any]:
    megatron_config = {}
    for k, hf_keys in config_mapping.items():
        for hf_k in hf_keys:
            if hasattr(config, hf_k):
                hf_v = getattr(config, hf_k)
                if hf_v is None:
                    continue
                if k == 'rotary_base':
                    megatron_config[k] = int(hf_v)
                elif k in {'untie_embeddings_and_output_weights', 'moe_router_pre_softmax'}:
                    megatron_config[k] = not hf_v
                elif k == 'swiglu':
                    if hf_v == 'silu':
                        megatron_config[k] = True
                else:
                    if k == 'kv_lora_rank':
                        megatron_config['multi_latent_attention'] = True
                    elif k == 'hf_model_type':
                        if _internal_call:
                            k = 'llm_model_type'
                    megatron_config[k] = hf_v
                break
    for key in ['text_config', 'llm_config', 'thinker_config']:
        if hasattr(config, key):
            megatron_config.update(_convert_config(getattr(config, key), _internal_call=True))
    # compat llama3
    if getattr(config, 'rope_scaling', None) is not None:
        if isinstance(config.rope_scaling, int):
            megatron_config['rope_scaling'] = {'factor': config.rope_scaling, 'type': 'linear'},
        elif isinstance(config.rope_scaling, dict):
            megatron_config['rope_scaling'] = config.rope_scaling
    return megatron_config


def hf_to_mcore_config(hf_config: PretrainedConfig) -> Dict[str, Any]:
    res = _convert_config(hf_config)
    res['hf_config'] = hf_config
    hf_model_type = res.get('hf_model_type')
    llm_model_type = res.get('llm_model_type') or hf_model_type
    res['llm_model_type'] = llm_model_type

    first_k_dense_replace = res.pop('first_k_dense_replace', None)
    n_shared_experts = res.pop('n_shared_experts', None)
    layer_types = res.pop('layer_types', None)
    mlp_ffn_hidden_size = res.pop('mlp_ffn_hidden_size', None)
    interleave_moe_layer_step = res.pop('interleave_moe_layer_step', None)
    window_size = res.pop('window_size', None)
    rope_scaling = res.get('rope_scaling') or {}
    if llm_model_type in {'qwen3', 'qwen3_moe', 'qwen3_next'} or hf_model_type in {
            'qwen3_omni_moe', 'qwen3_omni', 'qwen3_vl', 'qwen3_vl_moe', 'qwen3_5', 'qwen3_5_moe'
    }:
        res['qk_layernorm'] = True
    if llm_model_type in {'qwen2_moe', 'qwen3_moe', 'qwen3_next'
                          } or hf_model_type in {'qwen3_omni_moe', 'qwen3_vl_moe', 'qwen3_5_moe'}:
        res.pop('ffn_hidden_size', None)
        if llm_model_type in {'qwen2_moe', 'qwen3_next'} or hf_model_type == 'qwen3_5_moe':
            res['moe_shared_expert_gate'] = True
    if llm_model_type in {'deepseek', 'deepseek_v2', 'deepseek_v3', 'kimi_k2', 'deepseek_v32', 'dots1'
                          } or hf_model_type == 'kimi_vl':
        if llm_model_type != 'deepseek':
            res['qk_layernorm'] = True
        res['moe_router_load_balancing_type'] = 'seq_aux_loss'
        res.pop('num_query_groups', None)  # https://github.com/NVIDIA/Megatron-LM/issues/1475
        if llm_model_type == 'dots1':
            res['moe_router_score_function'] = 'sigmoid'
        elif llm_model_type == 'deepseek_v32':
            res['experimental_attention_variant'] = 'dsa'
    elif llm_model_type == 'hunyuan':
        # Since HunYuan’s attention applies RoPE before using q/k_layernorm,
        # which is incompatible with megatron-core, support is not provided here.
        res['n_shared_experts'] = n_shared_experts
        for key in ['moe_ffn_hidden_size', 'n_shared_experts', 'moe_router_topk']:
            val = res.get(key)
            if isinstance(val, list) and val and min(val) == max(val):
                res[key] = val[0]
        n_shared_experts = res.pop('n_shared_experts')
    elif llm_model_type in {'ernie4_5', 'ernie4_5_moe', 'glm4'}:
        res['rotary_interleaved'] = True
    elif llm_model_type == 'gpt_oss':
        res['add_bias_linear'] = True
        res['bias_dropout_fusion'] = False
        res['softmax_type'] = 'learnable'
        res['swiglu'] = False
        res['quick_geglu'] = True
        res['activation_func_clamp_value'] = 7
        res['glu_linear_offset'] = 1
        res['window_size'] = f'{window_size},0'
        if layer_types is None:
            res['window_attn_skip_freq'] = '2'
        else:
            window_attn_skip_freq = ','.join(['1' if lt == 'sliding_attention' else '0' for lt in layer_types])
            res['window_attn_skip_freq'] = f'[{window_attn_skip_freq}]'
    elif llm_model_type in {'glm4_moe', 'glm4_moe_lite', 'glm_moe_dsa'} or hf_model_type == 'glm4v_moe':
        res['moe_router_score_function'] = 'sigmoid'
        if llm_model_type in {'glm4_moe_lite', 'glm_moe_dsa'}:
            res['qk_layernorm'] = True
            res.pop('num_query_groups', None)
        if llm_model_type == 'glm_moe_dsa':
            res['experimental_attention_variant'] = 'dsa'
    elif llm_model_type == 'qwen3_next' or hf_model_type in {'qwen3_5', 'qwen3_5_moe'}:
        use_mcore_gdn = get_env_args('USE_MCORE_GDN', bool, True)
        res['layernorm_zero_centered_gamma'] = True
        res['attention_output_gate'] = True
        if use_mcore_gdn and llm_model_type != 'qwen3_next':
            res['experimental_attention_variant'] = 'gated_delta_net'
        res.setdefault('linear_attention_freq', 4)
    elif llm_model_type == 'minimax_m2':
        res['add_qkv_bias'] = False
    elif hf_model_type == 'llama4':
        qk_layernorm = res.pop('qk_layernorm', False)
        if qk_layernorm:
            res['qk_l2_norm'] = True
        res['no_rope_freq'] = 4
        res['moe_apply_probs_on_input'] = True
        res['rotary_interleaved'] = True
        res['moe_router_score_function'] = 'sigmoid'
        res['moe_ffn_hidden_size'] = res['ffn_hidden_size']
        res['ffn_hidden_size'] = mlp_ffn_hidden_size
        res['moe_router_enable_expert_bias'] = False
        res['moe_shared_expert_intermediate_size'] = res['moe_ffn_hidden_size']
        if interleave_moe_layer_step > 1:
            moe_layer_freq = [
                '1' if i % interleave_moe_layer_step == (interleave_moe_layer_step - 1) else '0'
                for i in range(res['num_layers'])
            ]
            res['moe_layer_freq'] = f"[{','.join(moe_layer_freq)}]"
    elif hf_model_type == 'glm4v':
        res['rotary_interleaved'] = True

    elif llm_model_type == 'mistral4':
        # MLA: same structure as DeepSeek-V2; q/kv layernorms required
        res['qk_layernorm'] = True
        # MLA does not use GQA; drop num_query_groups to avoid megatron-core bug #1475
        res.pop('num_query_groups', None)
        # rope_parameters is a nested dict; _convert_config only handles flat attributes,
        # so we extract the relevant fields manually here.
        _text_cfg = getattr(res['hf_config'], 'text_config', res['hf_config'])
        _rope_params = getattr(_text_cfg, 'rope_parameters', None) or {}
        if isinstance(_rope_params, dict):
            if 'rope_theta' in _rope_params and 'rotary_base' not in res:
                res['rotary_base'] = int(_rope_params['rope_theta'])
            if ('original_max_position_embeddings' in _rope_params
                    and 'original_max_position_embeddings' not in res):
                res['original_max_position_embeddings'] = _rope_params['original_max_position_embeddings']
            if _rope_params.get('rope_type') == 'yarn' or _rope_params.get('type') == 'yarn':
                # Pass the full rope_parameters dict as rope_scaling so megatron-core
                # can apply YaRN frequency scaling at runtime.
                res['rope_scaling'] = _rope_params
        # All 36 layers are MoE (first_k_dense_replace=0 is handled by the generic block below)
        # Remove dense ffn_hidden_size since all layers use moe_ffn_hidden_size
        res.pop('ffn_hidden_size', None)

    elif llm_model_type == 'ministral3':
        # Dense LLM wrapped in Mistral3ForConditionalGeneration; no MoE, no MLA.
        # rope_parameters is a nested dict (same pattern as mistral4); extract manually.
        _text_cfg = getattr(res['hf_config'], 'text_config', res['hf_config'])
        _rope_params = getattr(_text_cfg, 'rope_parameters', None) or {}
        if isinstance(_rope_params, dict):
            if 'rope_theta' in _rope_params and 'rotary_base' not in res:
                res['rotary_base'] = int(_rope_params['rope_theta'])
            if ('original_max_position_embeddings' in _rope_params
                    and 'original_max_position_embeddings' not in res):
                res['original_max_position_embeddings'] = _rope_params['original_max_position_embeddings']
            if _rope_params.get('rope_type') == 'yarn' or _rope_params.get('type') == 'yarn':
                res['rope_scaling'] = _rope_params
        # Ministral-3 has no attention/QKV bias; ModelConfig defaults add_qkv_bias=True,
        # so we must explicitly disable it to avoid the bridge looking for q_proj.bias.
        res['add_qkv_bias'] = False

    elif llm_model_type in ('gemma4', 'gemma4_text'):
        # Gemma4-26B-A4B: dense GQA LLM wrapped in Gemma4ForConditionalGeneration.
        # Phase-1 support: trains the dense MLP path only; MoE experts and PLE are
        # excluded from weight mapping in Gemma4Bridge.
        _text_cfg = getattr(res['hf_config'], 'text_config', res['hf_config'])

        # head_dim: local SWA layers use 256, global layers use 512.
        # Megatron-Core ModelConfig has a single kv_channels field, so we
        # normalise to the local head_dim (256) for phase-1.
        res['kv_channels'] = getattr(_text_cfg, 'head_dim', 256)

        # Sliding-window local attention: window_size from config (default 512,
        # A4B likely 1024).  Every 6th layer (positions 5,11,...) is full attention,
        # so window_attn_skip_freq = 6 (layer_types list is 5 sliding + 1 full).
        # ModelConfig.tuple_type() requires a string "N,0"; the second element (0)
        # means no window cap for full-attention layers.
        _swa = getattr(_text_cfg, 'sliding_window', 512)
        res['window_size'] = f'{_swa},0'
        layer_types = getattr(_text_cfg, 'layer_types', [])
        if layer_types:
            # Strict derivation: require a uniform (period-N) sliding+full pattern,
            # i.e. every N-th layer (0-indexed at N-1) is full_attention and the
            # rest are sliding_attention. Fail loudly on any deviation instead of
            # silently falling back to skip_freq=6 — that silent default previously
            # masked real config drift.
            full_indices = [i for i, t in enumerate(layer_types) if t == 'full_attention']
            assert len(full_indices) >= 1, (
                f'gemma4: layer_types has no full_attention layer: {layer_types}'
            )
            if len(full_indices) == 1:
                period = full_indices[0] + 1
            else:
                periods = [full_indices[i+1] - full_indices[i]
                           for i in range(len(full_indices) - 1)]
                assert len(set(periods)) == 1, (
                    f'gemma4: non-uniform window_attn_skip_freq; '
                    f'full layer indices={full_indices}, periods={periods}'
                )
                period = periods[0]
                # Also validate the leading run length matches the period.
                assert full_indices[0] == period - 1, (
                    f'gemma4: first full layer at idx {full_indices[0]}, '
                    f'expected {period - 1} for period {period}'
                )
            # Verify every position in layer_types matches (full at (i+1)%period==0).
            for i, t in enumerate(layer_types):
                expected = 'full_attention' if (i + 1) % period == 0 else 'sliding_attention'
                assert t == expected, (
                    f'gemma4: layer_types[{i}]={t!r}, expected {expected!r} '
                    f'for uniform period {period}. Full layer_types={layer_types}'
                )
            res['window_attn_skip_freq'] = period

        # RoPE: use sliding-attention (local) rope config as the global mcore setting.
        # Global-attention layers use a different rope_theta (1e6) and partial_rotary_factor
        # (0.25); these are approximated by the local config in phase-1.
        # Note: Gemma4TextConfig exposes rope_parameters as a rope_scaling property, which
        # is a nested dict {sliding_attention: {...}, full_attention: {...}}.
        # _convert_config picks this up via getattr and sets res['rope_scaling'] to the
        # nested dict; we must clear it here so ModelConfig.rope_scaling stays None and
        # _get_rope_type() correctly falls back to 'default'.
        _rope_params = getattr(_text_cfg, 'rope_parameters', {}) or {}
        _local_rope = _rope_params.get('sliding_attention', {})
        if _local_rope.get('rope_theta'):
            res['rotary_base'] = int(_local_rope['rope_theta'])
        # Clear the nested rope_scaling – mcore uses plain default RoPE for gemma4 phase-1.
        res['rope_scaling'] = None

        # FP8 MoE: padding ensures expert token counts align to 16
        # (FP8 GEMM leading dimension requirement). Only enable when fp8/fp4 is active.
        res['moe_router_padding_for_quantization'] = bool(res.get('fp8') or res.get('fp4'))

        # Gemma4 FFN: act_fn(gate_proj(x)) * up_proj(x) with gelu_pytorch_tanh as the
        # gating activation.  This is a Gated Linear Unit (GLU) — same structure as
        # SwiGLU but with gelu(approximate='tanh') instead of silu.
        # → swiglu=False so silu is NOT used; geglu_tanh=True enables the GLU path
        #   with gelu_pytorch_tanh and sets gated_linear_unit=True so mcore allocates
        #   linear_fc1 with shape [2*ffn_hidden_size, hidden_size].
        # Previously this was set to quick_geglu=True, which uses OpenAI-style
        # x*sigmoid(1.702*x). That diverges sharply from gelu_tanh on large
        # activations and produced ~0.68 max_abs error in down_proj.in even at fp32
        # (op_diff_layer0_only.py confirmed this is the dominant error source).
        res['swiglu'] = False
        res['geglu_tanh'] = True

        # Gemma4 attention has q_norm and k_norm (RMSNorm per head, with_scale=True).
        # Enable qk_layernorm so mcore allocates q_layernorm/k_layernorm modules and
        # the weight mapping in _set_qk_layernorm picks up q_norm.weight / k_norm.weight.
        res['qk_layernorm'] = True

        # No QKV bias.
        res['add_qkv_bias'] = False

        # Gemma4 attention uses scaling=1.0 (NOT 1/sqrt(head_dim)).
        # HF Gemma4Attention.__init__: self.scaling = 1.0
        # Mcore default: softmax_scale = 1/sqrt(kv_channels) = 1/sqrt(256) ≈ 0.0625
        # Without this override the QK dot products are 16× too small → wrong softmax → wrong logits.
        res['softmax_scale'] = 1.0


        # lm_head is tied to embed_tokens; untie_embeddings_and_output_weights = True
        # because Gemma4Loader sets tie_word_embeddings=False before weight loading.
        res['untie_embeddings_and_output_weights'] = True

        # MoE: do NOT expose num_moe_experts to mcore TransformerConfig.
        # Gemma4 MoE is handled entirely by Gemma4TransformerLayer (custom module);
        # mcore's native MoE layer (MoELayer) is NOT used.  Exposing num_moe_experts
        # would cause mcore to build MoELayer inside TransformerLayer, conflicting with
        # our custom wrapper.  EP process groups are initialized separately via
        # expert_model_parallel_size in MegatronArguments; Gemma4Bridge._wrap_layers
        # reads ep_rank/ep_size directly from parallel_state.
        for _k in ('num_moe_experts', 'moe_ffn_hidden_size', 'moe_router_topk'):
            res.pop(_k, None)

    if 'partial_rotary_factor' not in res and 'partial_rotary_factor' in rope_scaling:
        res['partial_rotary_factor'] = rope_scaling['partial_rotary_factor']
    if 'rotary_base' not in res and 'rope_theta' in rope_scaling:
        res['rotary_base'] = rope_scaling['rope_theta']
    if rope_scaling.get('mrope_section') is not None:
        res['position_embedding_type'] = 'mrope'
        res['mrope_section'] = rope_scaling['mrope_section']
        mrope_interleaved = rope_scaling.get('mrope_interleaved', False) or rope_scaling.get('interleaved', False)
        res['mrope_interleaved'] = mrope_interleaved

    if first_k_dense_replace is not None:
        res['moe_layer_freq'] = f'[0]*{first_k_dense_replace}+[1]*{res["num_layers"] - first_k_dense_replace}'
    if res.get('moe_router_score_function', 'softmax') == 'sigmoid' and 'moe_router_enable_expert_bias' not in res:
        res['moe_router_enable_expert_bias'] = True
    if n_shared_experts is not None and 'moe_shared_expert_intermediate_size' not in res:
        res['moe_shared_expert_intermediate_size'] = n_shared_experts * res['moe_ffn_hidden_size']
    return res
