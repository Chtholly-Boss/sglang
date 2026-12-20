# SPDX-License-Identifier: Apache-2.0
"""Experimental post-load state transport for DeepSeek V4.1.

Tensor payloads use the existing IPC transport. The manifest contains only
references and primitive metadata; no tensors, callables, or CUDA resources.
Host Engram uses daemon-owned memfds or CUDA HOST_NUMA VMM allocations. Mutable request state is not cached.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata
import json
import os

import torch

STATE_ENTRY = "__sglang_model_state__"
TENSOR_PREFIX = "__sglang_model_tensor__/"
CONTRACT = "deepseek_v41_post_load_v5"
# Post-load flags consumed by the model, rather than purely constructor flags.
MODULE_FLAGS = (
    "ape_converted",
    "_mxfp4_backend",
    "_mega_moe_weights_built",
    "_mega_moe_weights_localized",
    "_derived_weight_cache_error",
    "mega_wq_b_permuted",
    "deepgemm_mxfp8_input",
    "small_m_w8a16",
    "block_fp8_mxfp8_ready",
    "intermediate_size_per_partition",
    "hidden_pad",
    "intermediate_pad",
    "pad_id",
    "image_token_id",
    "k_scale_float",
    "v_scale_float",
    "use_padded_loading",
)
PARAM_FLAGS = ("format_ue8m0", "power_of_two")


def is_dsv41(model_config) -> bool:
    cfg = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    return getattr(cfg, "model_type", None) in ("deepseek_v41", "deepseek_v4.1")


def recovery_enabled(extra_config) -> bool:
    if isinstance(extra_config, str):
        extra_config = json.loads(extra_config)
    return (
        isinstance(extra_config, dict)
        and extra_config.get("dsv41_weight_cache") is True
    )


def model_state_contract(model_config, extra_config) -> str:
    if not is_dsv41(model_config):
        if recovery_enabled(extra_config):
            raise ValueError("dsv41_weight_cache requires a DeepSeek V4.1 model")
        return ""
    if isinstance(extra_config, str):
        extra_config = json.loads(extra_config)
    if not isinstance(extra_config or {}, dict):
        raise ValueError("model-loader-extra-config must be a JSON object")
    if (extra_config or {}).get("dsv41_weight_cache") is not True:
        raise ValueError(
            "DeepSeek V4.1 IPC recovery is experimental; explicitly set "
            "model-loader-extra-config must contain dsv41_weight_cache=true."
        )
    return CONTRACT


def cache_config(spec, model_config, extra_config):
    """Extend a v1 LoadSpec only when the V4.1 post-load contract is active."""
    import msgspec

    config = msgspec.to_builtins(spec)
    contract = model_state_contract(model_config, extra_config)
    if contract:
        from sglang.srt.runtime_context import get_exec, get_server_args

        execution = get_exec()
        engram = execution.offload.engram_config
        text = model_config.hf_text_config
        if getattr(text, "engram_layer_ids", ()):
            from sglang.srt.layers.engram import resolve_engram_config

            columns = (text.engram_max_ngram_size - 1) * text.engram_n_heads
            engram = resolve_engram_config(columns)

        config["model_state_contract"] = contract
        config["weight_layout_hash"] = layout_fingerprint(
            model_config,
            get_server_args(),
            engram_config=engram,
            dsv4_attn_backend=execution.kernel.dsv4_attn_backend,
        )
    return config


def host_table_backend(extra_config):
    if isinstance(extra_config, str):
        extra_config = json.loads(extra_config)
    backend = (extra_config or {}).get("dsv41_host_table_backend", "memfd")
    if backend not in ("memfd", "cuda_vmm"):
        raise ValueError("dsv41_host_table_backend must be memfd or cuda_vmm")
    return backend


def layout_fingerprint(
    model_config, server_args, *, engram_config=None, dsv4_attn_backend=None
) -> str:
    """Stamp choices that change packed weights or derived model state."""
    from sglang.srt.arg_groups.engram_config import EngramConfig

    if engram_config is None:
        engram_config = getattr(server_args, "engram_config", None)
    if isinstance(engram_config, str):
        engram_config = json.loads(engram_config)
    if not isinstance(engram_config, EngramConfig):
        engram_config = EngramConfig.from_dict(engram_config or {})
    fields = (
        "moe_a2a_backend",
        "moe_runner_backend",
        "fp8_gemm_runner_backend",
        "fp4_gemm_runner_backend",
        "bf16_gemm_backend",
        "quantization",
        "enable_shared_experts_fusion",
        "enable_deterministic_inference",
        "flashinfer_mxfp4_moe_precision",
        "enable_symm_mem",
    )
    data = {
        "contract": CONTRACT,
        "engram": dataclasses.asdict(engram_config),
        "dsv4_attn_backend": dsv4_attn_backend
        or getattr(server_args, "dsv4_attn_backend", None),
        "host_backend": host_table_backend(
            getattr(server_args, "model_loader_extra_config", None)
        ),
        "config": model_config.hf_config.to_dict(),
        "flags": {k: getattr(server_args, k, None) for k in fields},
        "env": {
            k: v
            for k, v in sorted(os.environ.items())
            if k.startswith(
                (
                    "SGLANG_OPT_",
                    "SGLANG_DSV4",
                    "SGLANG_ENABLE_DSV41_ENGRAM",
                    "SGLANG_DEEPGEMM_",
                    "SGLANG_MXFP",
                    "SGLANG_USE_AITER",
                )
            )
        },
    }
    libraries = {}
    for package in (
        "sglang-kernel",
        "flashinfer-python",
        "deep-gemm",
        "sgl-deep-gemm",
        "triton",
        "tvm-ffi",
        "tilelang",
    ):
        try:
            libraries[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            libraries[package] = ""
    data["libraries"] = libraries
    # Two checkouts may have the same library version but different weight
    # transforms. Include source content, not paths, in the identity.
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    paths = (
        "weight_cache/model_state.py",
        "weight_cache/daemon.py",
        "weight_cache/ipc_loader.py",
        "model_executor/model_runner_components/load_model_utils.py",
        "model_loader/loader.py",
        "models/deepseek_v4.py",
        "models/deepseek_v4_platform_stage.py",
        "layers/attention/deepseek_v4_mega_backend.py",
        "layers/engram.py",
        "weight_cache/transport.py",
        "weight_cache/host_vmm.py",
        "layers/attention/dsv4/compressor.py",
        "layers/quantization/fp8.py",
        "layers/quantization/fp8_utils.py",
        "layers/quantization/fp4_utils.py",
        "layers/quantization/unquant.py",
        "layers/quantization/mxfp4_flashinfer_trtllm_moe.py",
        "layers/moe/mega_moe.py",
    )
    data["source"] = {
        p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in paths
    }
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def _primitive(value):
    if value is None or type(value) in (bool, int, float, str):
        return True
    return isinstance(value, (list, tuple)) and all(_primitive(v) for v in value)


def _tensor_tree(value):
    if isinstance(value, torch.Tensor):
        return True
    return (
        isinstance(value, (tuple, list))
        and bool(value)
        and all(_tensor_tree(v) or v is None for v in value)
    )


def _class_name(obj):
    cls = type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def constructor_schema(model):
    """Describe registrations without retaining storage during checkpoint loading."""
    return {
        name: [list(t.shape), str(t.dtype), is_param, list(t.stride())]
        for is_param, tensors in (
            (True, model.named_parameters(remove_duplicate=False)),
            (False, model.named_buffers(remove_duplicate=False)),
        )
        for name, t in tensors
    }


def _check_fixed_weight_layout(model, changes):
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    modules = dict(model.named_modules(remove_duplicate=False))
    for name in changes:
        path, _, leaf = name.rpartition(".")
        if leaf != "weight":
            continue
        owner = modules.get(path)
        if isinstance(
            owner, (torch.nn.Embedding, torch.nn.LayerNorm, torch.nn.RMSNorm, RMSNorm)
        ) or (
            isinstance(owner, VocabParallelEmbedding)
            and isinstance(owner.quant_method, UnquantizedEmbeddingMethod)
        ):
            raise ValueError(f"V4.1 IPC immutable weight layout changed: {name}")


def export_model_state(model, state_tensors, before=None):
    """Capture derived tensor references and metadata after weight transforms.

    This runs before any request/KV initialization. Module registries and
    quantization runner objects remain constructed in the client; they are
    never pickled. Derived tensor trees keep their tuple/list structure.
    """
    manifest = {
        "contract": CONTRACT,
        "schema": {},
        "objects": {},
        "attrs": [],
        "params": {},
        "extras": {},
        "strides": {},
    }
    for name, (tensor, is_param) in state_tensors.items():
        manifest["schema"][name] = [list(tensor.shape), str(tensor.dtype), is_param]
        manifest["strides"][name] = list(tensor.stride())
    post = {
        name: [*spec, manifest["strides"][name]]
        for name, spec in manifest["schema"].items()
    }
    if before is None:
        before = constructor_schema(model)
    # Most slots keep their original layout. Only a real post-load change or
    # added/removed registration needs a second schema on the wire.
    manifest["constructor_changes"] = {
        name: before.get(name)
        for name in before.keys() | post.keys()
        if before.get(name) != post.get(name)
    }
    _check_fixed_weight_layout(model, manifest["constructor_changes"])
    tensor_ids = {}

    def encode(value):
        if isinstance(value, torch.Tensor):
            key = tensor_ids.get(id(value))
            if key is None:
                key = f"{TENSOR_PREFIX}{len(tensor_ids)}"
                tensor_ids[id(value)] = key
                state_tensors[key] = (value.detach(), False)
                manifest["extras"][key] = [list(value.shape), str(value.dtype)]
                manifest["strides"][key] = list(value.stride())
            return {"tensor": key}
        return {
            "tuple" if isinstance(value, tuple) else "list": [
                None if v is None else encode(v) for v in value
            ]
        }

    def capture(path, obj, quant=False):
        manifest["objects"][path] = _class_name(obj)
        for attr, value in vars(obj).items():
            if _tensor_tree(value):
                manifest["attrs"].append([path, attr, encode(value)])
            elif attr in MODULE_FLAGS or (quant and _primitive(value)):
                if not _primitive(value):
                    raise ValueError(f"Non-primitive post-load flag: {path}.{attr}")
                manifest["attrs"].append([path, attr, {"value": value}])

    for path, module in model.named_modules():
        capture(path, module)
        method = getattr(module, "quant_method", None)
        if method is not None:
            qpath = f"{path}.quant_method" if path else "quant_method"
            capture(qpath, method, quant=True)
            wrapped = getattr(method, "_fp8", None)
            if wrapped is not None:
                capture(qpath + "._fp8", wrapped, quant=True)
    for name, param in model.named_parameters(remove_duplicate=False):
        flags = {k: getattr(param, k) for k in PARAM_FLAGS if hasattr(param, k)}
        if flags:
            manifest["params"][name] = flags
    return manifest


def host_table_exports(model, state_tensors):
    """Describe registered Engram views without serializing CPU tensor payloads."""
    entries, fds = {}, []
    for path, module in model.named_modules():
        table = getattr(module, "host_table", None)
        if table is None:
            continue
        if table.fd is None:
            raise ValueError(
                "IPC host Engram requires daemon-owned shareable host storage"
            )
        descriptor = {
            "index": len(fds),
            "module": path,
            "layout": table.layout,
            "nbytes": table.nbytes,
        }
        if getattr(table, "backend", "memfd") == "cuda_vmm":
            descriptor.update(
                backend="cuda_vmm",
                allocation_nbytes=table._vmm.allocation_nbytes,
                numa_id=table._vmm.numa_id,
            )
        fds.append(table.fd)
        for attr in ("weight", "scale"):
            name = f"{path}.{attr}"
            tensor, is_param = state_tensors[name]
            if tensor.device.type != "cpu" or not tensor.is_contiguous():
                raise ValueError(f"Invalid host Engram tensor: {name}")
            entries[name] = {
                "host_table": descriptor,
                "host_offset": tensor.data_ptr() - table.bytes.data_ptr(),
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype).replace("torch.", ""),
                "is_param": is_param,
            }
    return entries, fds


def _resolve(model, path):
    obj = model
    for part in path.split(".") if path else ():
        obj = getattr(obj, part)
    return obj


def validate_model_state(model, manifest):
    if manifest.get("contract") != CONTRACT:
        raise ValueError("Missing or incompatible V4.1 post-load state contract")
    if set(manifest["strides"]) != set(manifest["schema"]) | set(manifest["extras"]):
        raise ValueError("V4.1 IPC stride schema does not match the exported tensors")
    for path, cls in manifest["objects"].items():
        if _class_name(_resolve(model, path)) != cls:
            raise ValueError(f"V4.1 IPC object class mismatch at {path}")


def validate_constructor_schema(model, manifest):
    post = manifest["schema"]
    strides = manifest["strides"]
    before = {name: [*spec, strides[name]] for name, spec in post.items()}
    changes = manifest["constructor_changes"]
    _check_fixed_weight_layout(model, changes)
    for name, original in changes.items():
        if original is None:
            del before[name]  # created by the owner's post-load processing
        else:
            before[name] = original
    current = constructor_schema(model)
    for name in current.keys() | before.keys():
        if current.get(name) != before.get(name):
            raise ValueError(f"V4.1 IPC constructor schema mismatch: {name}")


def validate_mega_views(model):
    """Check that the kernels read the same views the owner prepared."""
    for module in model.modules():
        if getattr(module, "mega_wq_b_permuted", False):
            wq_b = module.wq_b
            if not wq_b.quant_method.use_mxfp8:
                block_n, block_k = wq_b.quant_method.weight_block_size
                n, k = wq_b.weight.shape
                if block_n != 16 or wq_b.weight_scale_inv.shape != (
                    (n + block_n - 1) // block_n,
                    (k + block_k - 1) // block_k,
                ):
                    raise ValueError("Invalid permuted FlashMLA Mega wq_b scale layout")
        if not getattr(module, "_mega_moe_weights_built", False):
            continue
        for label, pair, weight, scale in (
            (
                "w13",
                module.mega_l1_weights,
                module.w13_weight,
                module.mega_w13_weight_scale_utccp,
            ),
            (
                "w2",
                module.mega_l2_weights,
                module.w2_weight,
                module.mega_w2_weight_scale_utccp,
            ),
        ):
            packed, kernel_scale = pair
            if getattr(module, "_mega_moe_weights_localized", False):
                packed = packed.transpose(0, 1)
            for role, actual, expected in (
                ("weight", packed, weight),
                ("scale", kernel_scale, scale),
            ):
                if (
                    actual.device != expected.device
                    or actual.data_ptr() != expected.data_ptr()
                    or actual.dtype != expected.dtype
                    or actual.shape != expected.shape
                    or actual.stride() != expected.stride()
                ):
                    raise ValueError(f"Invalid MegaMoE {label} {role} alias")


def restore_model_state(model, manifest, tensors):
    validate_model_state(model, manifest)

    def decode(value):
        if "tensor" in value:
            return tensors[value["tensor"]]
        if "value" in value:
            return value["value"]
        if "tuple" in value:
            return tuple(None if v is None else decode(v) for v in value["tuple"])
        if "list" in value:
            return [None if v is None else decode(v) for v in value["list"]]
        raise ValueError("Invalid V4.1 tensor descriptor")

    for path, attr, value in manifest["attrs"]:
        setattr(_resolve(model, path), attr, decode(value))
    for name, flags in manifest["params"].items():
        for flag, value in flags.items():
            if flag not in PARAM_FLAGS:
                raise ValueError(f"Unknown V4.1 parameter flag: {flag}")
            setattr(_resolve(model, name), flag, value)
    validate_mega_views(model)
    # Bind only process-local references. Never call post_load_weights(), which
    # would transform shared scales/APE a second time and corrupt all clients.
    layers = getattr(getattr(model, "model", None), "layers", ())
    for i, layer in enumerate(layers):
        mlp = getattr(layer, "mlp", None)
        topk_config = getattr(getattr(mlp, "topk", None), "topk_config", None)
        gate = getattr(mlp, "gate", None)
        if topk_config is not None and gate is not None:
            # TopKConfig is a dataclass, not a registered module. Its cached
            # parameter reference still points to the constructor's meta bias.
            topk_config.correction_bias = gate.e_score_correction_bias
        if hasattr(layer, "_init_hyper_connections"):
            layer._init_hyper_connections()
        if hasattr(layer, "bind_next"):
            layer.bind_next(layers[i + 1] if i + 1 < len(layers) else None)
