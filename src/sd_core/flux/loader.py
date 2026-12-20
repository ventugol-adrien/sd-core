import gc
from pathlib import Path

import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    Flux2KleinPipeline,
    Flux2Transformer2DModel,
)
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from sd_core.core.fp8 import Fp8Linear
from sd_core.core.model_cache import cached_model

FLUX_DTYPE = torch.bfloat16
FLUX_KLEIN_HIDDEN_LAYERS = (9, 18, 27)


def encode_prompt(components: Path, prompt: str) -> torch.Tensor:
    def load_encoder():
        tokenizer = AutoTokenizer.from_pretrained(
            components / "tokenizer", local_files_only=True
        )
        encoder = AutoModelForCausalLM.from_pretrained(
            components / "text_encoder", dtype=FLUX_DTYPE, local_files_only=True
        )
        _truncate_flux_encoder(encoder, max(FLUX_KLEIN_HIDDEN_LAYERS) + 1)
        return encoder, tokenizer

    encoder, tokenizer = cached_model(
        "flux", ("encoder", components), load_encoder
    )
    return _klein_qwen3_embed(encoder, tokenizer, prompt)


def load_pipeline[P: Flux2KleinPipeline](
    components: Path, checkpoint: Path, vae_tiling: bool, pipeline_type: type[P]
) -> P:
    def load():
        transformer = _load_flux_transformer_single_file(checkpoint, components)
        pipe = pipeline_type.from_pretrained(
            components,
            text_encoder=None,
            tokenizer=None,
            transformer=transformer,
            torch_dtype=FLUX_DTYPE,
            local_files_only=True,
        )
        pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(pipe.scheduler.config)
        return pipe

    pipe = cached_model(
        "flux", ("pipeline", pipeline_type, checkpoint, components), load
    )
    if vae_tiling:
        pipe.vae.enable_tiling()
    else:
        pipe.vae.disable_tiling()
    return pipe


def _truncate_flux_encoder(text_encoder, keep_layers: int) -> None:
    """Drop Qwen3 decoder layers the Klein stack never reads.

    Klein extracts ``hidden_states[k]`` for k in FLUX_KLEIN_HIDDEN_LAYERS; in HF
    ``hidden_states[k]`` is the *raw* state appended before layer ``k`` runs (= output
    of layer ``k-1``). Keeping ``max(k)+1`` layers leaves layer ``max(k)`` present so
    ``hidden_states[max(k)]`` stays bit-exact, while layers above it (and their compute
    + RAM) are removed. The trailing ``norm``/``lm_head`` are left intact but unused.
    """
    inner = getattr(text_encoder, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None or len(layers) <= keep_layers:
        return
    before = len(layers)
    inner.layers = torch.nn.ModuleList(list(layers[:keep_layers]))
    # Keep configs consistent so forward()/cache-init iterate the truncated list.
    for cfg in (getattr(inner, "config", None), getattr(text_encoder, "config", None)):
        if cfg is not None and hasattr(cfg, "num_hidden_layers"):
            cfg.num_hidden_layers = keep_layers
    gc.collect()
    print(f"   truncated encoder {before} → {keep_layers} layers (Klein-used only)")


def _klein_qwen3_embed(text_encoder, tokenizer, prompt: str | None) -> torch.Tensor:
    """Replicate Klein's _get_qwen3_prompt_embeds but device-safe and lm_head-free.

    Runs only the inner Qwen3 model (skips the wasted vocab projection), moves each
    extracted hidden state to CPU before stacking (so a device_map split across the
    extraction layers doesn't raise), and reshapes to (B, seq, 3*hidden=12288).
    """
    prompts = [prompt or ""] if isinstance(prompt, (str, type(None))) else list(prompt)
    ids, masks = [], []
    for p in prompts:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inp = tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=512,
        )
        ids.append(inp["input_ids"])
        masks.append(inp["attention_mask"])

    input_ids = torch.cat(ids, dim=0)
    attention_mask = torch.cat(masks, dim=0)

    inner = text_encoder.model
    dev = next(inner.parameters()).device
    with torch.no_grad():
        out = inner(
            input_ids=input_ids.to(dev),
            attention_mask=attention_mask.to(dev),
            output_hidden_states=True,
            use_cache=False,
        )
    stacked = torch.stack(
        [
            out.hidden_states[k].to("cpu", dtype=FLUX_DTYPE)
            for k in FLUX_KLEIN_HIDDEN_LAYERS
        ],
        dim=1,
    )
    b, n, s, h = stacked.shape
    return stacked.permute(0, 2, 1, 3).reshape(b, s, n * h)


def _load_flux_transformer_single_file(
    transformer_file: Path, components_dir: Path
) -> "Flux2Transformer2DModel":
    """Load a single-file Flux2 transformer, handling the ComfyUI/BFL-native layout.

    diffusers' `Flux2Transformer2DModel.from_single_file` converter expects BFL-native
    keys (double_blocks.*, single_blocks.*, img_in, ...) but NOT the `model.diffusion_
    model.` wrapper that ComfyUI checkpoints (e.g. flow.safetensors) add — that prefix
    breaks the converter's block-index parsing. We strip the wrapper ourselves, run the
    official diffusers converter, and load the result into a transformer built from the
    base model's transformer config (same Klein architecture). Files without the wrapper
    fall straight through diffusers' own from_single_file path.
    """
    from safetensors.torch import load_file
    from diffusers.loaders.single_file_utils import (
        convert_flux2_transformer_checkpoint_to_diffusers,
    )

    raw = load_file(str(transformer_file))

    # Comfy-style FP8 Flux files carry scalar ``weight_scale`` and ``input_scale``
    # tensors plus a uint8 ``comfy_quant`` metadata tensor beside every E4M3 weight.
    # Diffusers' Flux2 converter treats these companions as model parameters and tries
    # to split fused-QKV metadata three ways. Remove them before conversion, but keep
    # the raw FP8 weights and carry their scales through a parallel conversion below so
    # the model never expands them to BF16.
    fp8_weights = [
        key
        for key, tensor in raw.items()
        if key.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn
    ]
    fp8_scales = {}
    fp8_shapes = {}
    for key in fp8_weights:
        layer = key[: -len(".weight")]
        scale_key = layer + ".weight_scale"
        input_scale_key = layer + ".input_scale"
        scale = raw.pop(scale_key, None)
        if scale is None or scale.numel() != 1:
            raise ValueError(
                f"Flux FP8 layer {layer!r} requires one scalar {scale_key!r}"
            )
        if not torch.isfinite(scale).all().item() or scale.item() <= 0:
            raise ValueError(f"Flux FP8 layer {layer!r} has invalid weight scale")
        raw.pop(input_scale_key, None)
        fp8_scales[key] = scale
        fp8_shapes[key] = tuple(raw[key].shape)

    for key in [key for key in raw if key.endswith(".comfy_quant")]:
        raw.pop(key)

    # Reject orphaned companions: accepting them would feed scalar scale tensors into
    # Diffusers' packed-QKV conversion and reproduce the opaque ``tensor.chunk`` error.
    orphan_scales = [
        key
        for key in raw
        if key.endswith(".weight_scale") or key.endswith(".input_scale")
    ]
    if orphan_scales:
        raise ValueError(
            f"Flux checkpoint has quantization scales without FP8 weights: "
            f"{orphan_scales[:8]}"
        )
    prefix = "model.diffusion_model."
    is_comfy_layout = any(k.startswith(prefix) for k in raw)
    if not is_comfy_layout and not fp8_weights:
        # Ordinary BFL-native BF16/F32 files have no quantization metadata, so let
        # Diffusers load them from disk through its standard single-file path.
        return Flux2Transformer2DModel.from_single_file(
            transformer_file,
            config=str(components_dir / "transformer"),
            torch_dtype=FLUX_DTYPE,
        )

    if is_comfy_layout:
        print(
            f"   stripping '{prefix}' wrapper from {len(raw)} keys "
            "(ComfyUI checkpoint)"
        )
        bfl = {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}
        source_fp8_scales = {
            k[len(prefix) :]: v for k, v in fp8_scales.items() if k.startswith(prefix)
        }
        source_fp8_shapes = {
            k[len(prefix) :]: shape
            for k, shape in fp8_shapes.items()
            if k.startswith(prefix)
        }
    else:
        print(
            f"   retaining {len(fp8_weights)} official BFL FP8 weights "
            "for weight-only FP8 execution"
        )
        bfl = raw
        source_fp8_scales = fp8_scales
        source_fp8_shapes = fp8_shapes
    del raw
    converted = convert_flux2_transformer_checkpoint_to_diffusers(bfl)
    del bfl
    gc.collect()

    # Run the same key conversion over small scale markers. Fused QKV scales are
    # expanded across the source output dimension so the converter splits them along
    # with the FP8 weight, preserving scalar or per-output-channel scales.
    scale_state = {}
    for key, scale in source_fp8_scales.items():
        output_channels = source_fp8_shapes[key][0]
        if scale.numel() == 1:
            scale_state[key] = scale.reshape(1, 1).expand(output_channels, 1)
        else:
            scale_state[key] = scale.reshape(output_channels, 1)
    converted_scales = convert_flux2_transformer_checkpoint_to_diffusers(scale_state)

    # Build the model on the meta device (zero RAM) and assign the converted bf16
    # tensors directly. from_config() would otherwise materialise a full fp32 empty
    # model (~36 GB) which, on top of the 18 GB converted dict, OOM-kills a 30 GB box.
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device

    with init_empty_weights():
        transformer = Flux2Transformer2DModel.from_config(
            Flux2Transformer2DModel.load_config(str(components_dir / "transformer"))
        )

    fp8_layers = [
        key[: -len(".weight")]
        for key, tensor in converted.items()
        if key.endswith(".weight") and tensor.dtype == torch.float8_e4m3fn
    ]
    for layer in fp8_layers:
        weight_key = layer + ".weight"
        scale = converted_scales.pop(weight_key, None)
        if scale is None:
            raise RuntimeError(f"Flux FP8 layer {layer!r} lost its weight scale")
        reference = transformer.get_submodule(layer)
        if not isinstance(reference, nn.Linear):
            raise RuntimeError(
                f"Flux FP8 layer {layer!r} targets {type(reference).__name__}, "
                "not Linear"
            )
        weight = converted.pop(weight_key)
        if tuple(weight.shape) != (reference.out_features, reference.in_features):
            raise RuntimeError(
                f"Flux FP8 layer {layer!r} has shape {tuple(weight.shape)}, "
                f"expected {(reference.out_features, reference.in_features)}"
            )
        replacement = Fp8Linear(
            reference.in_features,
            reference.out_features,
            bias=reference.bias is not None,
        )
        replacement.weight = weight
        replacement.weight_scale = _normalize_fp8_weight_scale(
            weight, scale.reshape(-1), layer
        )
        parent_path, _, child = layer.rpartition(".")
        parent = transformer.get_submodule(parent_path) if parent_path else transformer
        setattr(parent, child, replacement)

    if converted_scales:
        raise RuntimeError(
            f"Flux FP8 scale conversion left unexpected keys: "
            f"{sorted(converted_scales)[:8]}"
        )

    fp8_state_keys = {
        key
        for layer in fp8_layers
        for key in (layer + ".weight", layer + ".weight_scale")
    }
    expected = set(transformer.state_dict().keys()) - fp8_state_keys
    provided = set(converted.keys())
    missing = sorted(expected - provided)
    unexpected = sorted(provided - expected)
    if missing or unexpected:
        raise RuntimeError(
            f"Single-file transformer {transformer_file.name} did not match the "
            f"Klein architecture: {len(missing)} missing, {len(unexpected)} "
            f"unexpected keys. First missing={missing[:3]} unexpected={unexpected[:3]}."
        )

    # Pop while assigning so the converted dict and the model never both hold a full
    # copy. FP8 matrices were installed above; only the remaining dense tensors are
    # materialized here.
    for name in list(converted.keys()):
        set_module_tensor_to_device(
            transformer, name, "cpu", value=converted.pop(name), dtype=FLUX_DTYPE
        )
    del converted
    gc.collect()

    # Any parameter/buffer still on meta means it had no checkpoint value.
    stranded = [n for n, p in transformer.named_parameters() if p.is_meta]
    stranded += [n for n, b in transformer.named_buffers() if b.is_meta]
    if stranded:
        raise RuntimeError(
            f"Single-file transformer {transformer_file.name} left "
            f"{len(stranded)} tensor(s) uninitialised (meta): {stranded[:3]}."
        )
    return transformer


def _normalize_fp8_weight_scale(
    weight: torch.Tensor, scale: torch.Tensor, layer: str
) -> torch.Tensor:
    """Return a finite scalar or output-channel FP8 scale in FP32."""
    if scale.numel() == 1:
        normalized = scale.reshape(())
    elif scale.numel() == weight.shape[0]:
        normalized = scale.reshape(weight.shape[0])
    else:
        raise ValueError(
            f"FP8 layer {layer!r} has invalid weight_scale {tuple(scale.shape)}; "
            f"expected scalar or {weight.shape[0]} output scales"
        )
    normalized = normalized.to(torch.float32)
    if not torch.isfinite(normalized).all().item() or not (normalized > 0).all().item():
        raise ValueError(
            f"FP8 layer {layer!r} has non-finite or non-positive weight_scale"
        )
    return normalized
