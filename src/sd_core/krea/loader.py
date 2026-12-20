from pathlib import Path

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLQwenImage, Krea2Pipeline, Krea2Transformer2DModel
from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers
from PIL import Image
from safetensors.torch import load_file
from sd_models import KreaSettings
from torch import nn
from torch.nn import functional as F
from transformers import AutoProcessor, AutoTokenizer, Qwen3VLModel

from sd_core.core.fp8 import Fp8Linear
from sd_core.core.model_cache import cached_model
from sd_core.core.utils import resolve_model_path


class CompactTransformer(Krea2Transformer2DModel):
    def forward(self, hidden_states, encoder_hidden_states, timestep, position_ids,
                encoder_attention_mask=None, **kwargs):
        # All outputs share one prompt. Remove padding without renumbering rotary positions.
        if encoder_attention_mask is not None:
            valid = encoder_attention_mask[0].bool()
            length = valid.numel()
            encoder_hidden_states = encoder_hidden_states[:, valid]
            # CFG reuses the positive positions even if the empty prompt is shorter.
            image_positions = position_ids[-hidden_states.shape[1]:]
            position_ids = torch.cat((position_ids[:length][valid], image_positions))
        return super().forward(
            hidden_states, encoder_hidden_states, timestep, position_ids, **kwargs
        )


def load_transformer(base: Path, checkpoint: Path) -> CompactTransformer:
    def load() -> CompactTransformer:
        config = CompactTransformer.load_config(base / "transformer", local_files_only=True)
        with init_empty_weights():
            model = CompactTransformer.from_config(config)
        weights = convert_krea2_transformer_checkpoint_to_diffusers(
            load_file(checkpoint, device="cpu")
        )
        for name, layer in list(model.named_modules()):
            if not isinstance(layer, nn.Linear):
                continue
            weight = weights[f"{name}.weight"]
            if weight.dtype != torch.float8_e4m3fn or weight.shape != layer.weight.shape:
                raise ValueError(f"Incompatible Krea FP8 linear weight: {name}")
            with torch.device("meta"):
                replacement = Fp8Linear(layer.in_features, layer.out_features, layer.bias is not None)
            model.set_submodule(name, replacement)
            weights[f"{name}.weight_scale"] = torch.ones((), device=weight.device)
        for name, target in model.state_dict().items():
            value = weights[name]
            if value.shape != target.shape and name.endswith("scale_shift_table"):
                value = value.reshape(target.shape)
            if target.dtype == torch.float8_e4m3fn or name.endswith(".weight_scale"):
                weights[name] = value
            else:
                weights[name] = value.to(torch.bfloat16)
        model.load_state_dict(weights, assign=True, strict=True)
        return model.eval().to("cpu")

    return cached_model("krea2", ("transformer", base, checkpoint), load)


def load_vae(base: Path, settings: KreaSettings) -> AutoencoderKLQwenImage:
    def load() -> AutoencoderKLQwenImage:
        return AutoencoderKLQwenImage.from_pretrained(
            base / "vae", torch_dtype=torch.bfloat16, local_files_only=True
        ).to("cpu")

    vae = cached_model("krea2", ("vae", base), load)
    if settings.vae_tiling:
        vae.enable_tiling()
    else:
        vae.disable_tiling()
    return vae


def encoder_pipeline(settings: KreaSettings, scheduler) -> Krea2Pipeline:
    path = resolve_model_path(settings.encoder_path / "config.json").parent
    def load_encoder():
        encoder = Qwen3VLModel.from_pretrained(
            path, dtype=torch.bfloat16, local_files_only=True
        )
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        return encoder.eval(), tokenizer

    encoder, tokenizer = cached_model("krea2", ("encoder", path), load_encoder)
    return Krea2Pipeline(
        scheduler=scheduler, vae=None, text_encoder=encoder, tokenizer=tokenizer,
        transformer=None, is_distilled=True,
    )


def encode_references(
    pipe: Krea2Pipeline, prompt: str, images: list[Image.Image]
) -> tuple[torch.Tensor, torch.Tensor]:
    path = Path(pipe.tokenizer.name_or_path)
    processor = cached_model(
        "krea2", ("processor", path),
        lambda: AutoProcessor.from_pretrained(path, local_files_only=True),
    )
    marker = "<|vision_start|><|image_pad|><|vision_end|>"
    tokens = processor(
        text=[pipe.prompt_template_encode_prefix + marker * len(images) + prompt],
        images=images, return_tensors="pt", truncation=False,
        images_kwargs={"size": {"shortest_edge": 65536, "longest_edge": 262144}},
    )
    prefix = pipe.prompt_template_encode_start_idx
    suffix = pipe.tokenizer([pipe.prompt_template_encode_suffix], return_tensors="pt")
    length = tokens.input_ids.size(1) + suffix.input_ids.size(1) - prefix
    if length > 4096:
        raise ValueError(f"Krea reference conditioning requires {length} tokens; limit is 4096")
    padding = max(0, 512 - length)
    ids = torch.cat((
        F.pad(tokens.input_ids, (0, padding), value=pipe.tokenizer.pad_token_id),
        suffix.input_ids,
    ), dim=1)
    mask = torch.cat((F.pad(tokens.attention_mask, (0, padding)), suffix.attention_mask), dim=1).bool()
    types = F.pad(tokens.mm_token_type_ids, (0, padding + suffix.input_ids.size(1)))
    positions, _ = pipe.text_encoder.get_rope_index(
        input_ids=ids, mm_token_type_ids=types, image_grid_thw=tokens.image_grid_thw,
        attention_mask=mask,
    )
    output = pipe.text_encoder(
        input_ids=ids, attention_mask=mask, position_ids=positions,
        pixel_values=tokens.pixel_values.to(pipe.text_encoder.dtype),
        image_grid_thw=tokens.image_grid_thw, output_hidden_states=True, use_cache=False,
    )
    embeds = torch.stack([output.hidden_states[i] for i in pipe.text_encoder_select_layers], dim=2)
    if not torch.isfinite(embeds).all():
        raise ValueError("Krea reference encoder produced non-finite conditioning")
    return embeds[:, prefix:], mask[:, prefix:]
