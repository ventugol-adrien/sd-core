# sd-core: Flux FP8, Krea 2 FP8, SDXL and MiniMax-H3

Use Python 3.12 and `uv sync --extra rocm` or `uv sync --extra cuda` from
this directory. Add `--extra spatial` to install image-map tasks. The local
`sd-models` package is installed alongside `sd-core`.
The ROCm profile uses local wheels. Relative model paths are checked under `~/.local/share/`, then `~/`,
then `/`. Absolute and `~/` paths are used directly.

## FastAPI router

`sd_core.server.router` exposes one multipart `POST` endpoint for each CLI
command: `/flux_fp8_t2i`, `/flux_fp8_i2i`, `/krea2_fp8_t2i`,
`/krea2_fp8_i2i`, `/sdxl_t2i`, `/sdxl_i2i`, `/minimax_fp8_t2v`,
`/minimax_fp8_i2v`, `/upscale`, `/depth_map`, `/canny_edges`, `/pose_map`,
and `/cleanup`. `POST /cleanup` releases cached models and GPU cache without
stopping the application.
Mount the router in an application:

```python
from fastapi import FastAPI
from sd_core.server import router

app = FastAPI()
app.include_router(router, prefix="/sd")
```

Install the optional server dependencies with `uv sync --extra rocm --extra server`
or `uv sync --extra cuda --extra server`.

Generation settings are multipart form fields with the same names as the CLI
options (hyphenated options use hyphens, such as `batch-size` and
`negative-prompt`). Image-to-image endpoints accept repeated `init-image`
file fields; `upscale` accepts repeated `images` file fields, and map endpoints
accept one `image` file field. The `output` field controls the download name,
not a path written by the server. A single image or video is returned as a
streamed file; batches are streamed as a ZIP containing numbered images.
MiniMax routes return MP4 streams and require `ffmpeg` with `libx264`.

For example:

```bash
curl -X POST http://localhost:8000/sd/flux_fp8_i2i \
  -F prompt="A green apple" -F seed=42 -F strength=0.5 \
  -F init-image=@apple.png --output green.png
```

## ROCm TunableOp

The CLI and Python API read the local `.config/runtime.ini` once before
inference. Without this file, or on CUDA or CPU, PyTorch settings are unchanged.

```ini
[rocm]
tunableop = true
tunableop_path = ~/.local/share/sd/tunableop_results.csv
tunableop_tuning = false
```

Do not include the GPU number in the configured filename. PyTorch inserts it:
GPU 0 reads `~/.local/share/sd/tunableop_results0.csv`. Use a cache compatible
with your Torch build, ROCm libraries and GPU. Read-only mode requires an
existing cache and disables writes on exit. Enable `tunableop_tuning` to tune
missing shapes and save results on clean exit, or set `tunableop = false` to
disable TunableOp. Unset conflicting `PYTORCH_TUNABLEOP_ENABLED` or
`PYTORCH_TUNABLEOP_TUNING` environment settings and restart after changes.

## Flux FP8 text-to-image and image-to-image

Set `model_path = flux_models/flux_fp8.safetensors` in the preset.
The same search applies independently to Klein components in `flux_models/flux/`
(`model_index.json`, `tokenizer`, `text_encoder`, `transformer`, `scheduler`, `vae`).
Set `SD_FLUX_BASE_DIR` to use a different component directory.

```bash
uv run --extra rocm flux_fp8_t2i --prompt "A red apple" --seed 42 --output apple.png
uv run --extra rocm flux_fp8_i2i --init-image apple.png --prompt "A green apple" --strength 0.5 --output green.png
```

Use `--extra cuda` instead for NVIDIA. Both commands use the
`flux_fp8` preset by default. Use `--config` and `--preset` to select another
Flux FP8 configuration. `--batch-size 2` writes `apple-1.png` and `apple-2.png`.

```python
from sd_core import FluxPipeline
from sd_models import TextToImageRequest

pipeline = FluxPipeline.from_preset("flux_fp8")
images = pipeline.t2i("A red apple on a wooden table", seed=42)
images[0].save("apple.png")

request = TextToImageRequest(prompt="A pear", seed=7, width=512, height=512)
images = pipeline.execute(request)
edited = pipeline.i2i("A silver pear", init_image=images[0], strength=0.5, seed=7)
```

Pass a path, a Pillow image, or a nonempty list as `init_image`, or repeat
`--init-image` on the CLI. All references condition each output; the first
also supplies the starting canvas. Images are center-cropped to fit the
requested dimensions. Strength defaults to 0.75. Zero returns the fitted
first image without inference; intermediate values run at least one denoising
step; 1 starts from noise while retaining the references.

The editable checkout reads [.config/presets.ini](.config/presets.ini).
For a wheel installation, supply `config="/path/to/presets.ini"` to
`from_preset`. Overrides apply only to that request. The CPU encoder is
released before GPU inference; weights are loaded again on each call.
Distilled Klein checkpoints ignore CFG even if configured.

`FluxT2I` and `FluxI2I` both inherit directly from `Task`. Each owns its
prompt and, for editing, its source images. Both use an immutable `FluxContext`
(settings and seed) and shared model loading. `t2i` and `i2i` select their
pipelines directly. `run` and `execute` retain automatic selection for existing callers.
`sd_core.Pipeline` remains an alias for `FluxPipeline`.

## Krea 2 FP8 text-to-image and image-to-image

Use the local distilled checkpoint, Diffusers component directory (transformer
config, scheduler and VAE), and Qwen3-VL encoder/tokenizer/processor directory:

```ini
[krea2_fp8]
family = krea2
model = krea2_fp8
model_path = sd_models/krea2_fp8.safetensors
components_path = sd_models/krea2
encoder_path = sd_models/krea2_qwen3_vl_4b_abliterated
width = 1024
height = 1024
steps = 8
cfg = 0
strength = 0.75
batch_size = 1
vae_tiling = true
upscale = 1
```

```bash
uv run --extra rocm krea2_fp8_t2i --prompt "A red apple" --seed 42 --output apple.png
uv run --extra rocm krea2_fp8_i2i --prompt "A green apple" --init-image apple.png --strength 0.5 --output green.png
```

```python
from sd_core import KreaPipeline

pipeline = KreaPipeline.from_preset("krea2_fp8")
images = pipeline.t2i("A red apple", seed=42)
edited = pipeline.i2i("A green apple", init_image=images, strength=0.5, seed=42)
```

Width and height must be multiples of 16. Repeat `--init-image` to condition
on multiple references. The first image also supplies the fitted starting canvas.
Strength 0 returns fitted copies without inference; 1 uses noise with reference
conditioning. Qwen runs on CPU, with the VAE and FP8 transformer staged separately
on the GPU. All Krea weights are loaded locally.

## SDXL text-to-image and image-to-image

Add this section to the local, Git-ignored `.config/presets.ini` or pass `--config`:

```ini
[sdxl_juggernaut]
family = sdxl
model = juggernaut
model_path = sd_models/juggernaut.safetensors
save_pipeline = false
width = 1024
height = 1024
steps = 30
cfg = 7.0
batch_size = 1
vae_tiling = true
scheduler = dpmpp_2m
prediction_type = epsilon
strength = 0.5
negative_prompt =
```

```bash
uv run --extra rocm sdxl_t2i --prompt "A red apple" --negative-prompt "blur" --seed 42 --output apple.png
uv run --extra rocm sdxl_i2i --prompt "A green apple" --init-image apple.png --strength 0.5 --output green.png
```

```python
from sd_core import SdxlPipeline

pipeline = SdxlPipeline.from_preset("sdxl_juggernaut")
images = pipeline.t2i("A red apple", negative_prompt="blur", seed=42)
edited = pipeline.i2i("A green apple", init_image=images[0], strength=0.5, seed=42)
```

SDXL takes one starting image (path or Pillow image), center-cropped to fit the
requested dimensions. Use `--batch-size` for multiple variations. Strength
defaults to 0.5. Zero returns fitted copies without diffusion; positive values
run at least one denoising step, and 1 uses the full schedule.

Compel is enabled by default for both SDXL prompts in Python and the CLI.
For example, use `--prompt "A (red)++ apple" --negative-prompt "blur+"`.
Set `SD_SDXL_COMPEL=0` to use native Diffusers prompt encoding instead.
The flag is read for each generation and does not affect Flux or Krea.

Dimensions must be multiples of 8. Use `--scheduler euler --prediction-type v_prediction`
for checkpoints trained for v-prediction instead of the default DPM++ 2M Karras
and epsilon. The first conversion needs the SDXL base configuration, tokenizers
and `madebyollin/sdxl-vae-fp16-fix` from Hugging Face or its local cache.
Set `save_pipeline = true` to persist the converted Diffusers pipeline under
`$XDG_CACHE_HOME/sd-core/sdxl` (default `~/.cache/sd-core/sdxl`) and reuse it on
later runs. The converted model takes about 6.5 GB. With `save_pipeline = false`
(the default), each run loads directly from the source checkpoint and neither
reads nor writes a converted pipeline cache. Keep the original checkpoint in place.

## MiniMax-H3 text-to-video and first-frame image-to-video

Add the following to `.config/presets.ini` or use `--config`:

```ini
[minimax_fp8]
family = minimax
model = minimax_fp8
model_path = video_models/minimax_fp8.safetensors
encoder_path = sd_models/krea2_qwen3_vl_4b_abliterated
width = 960
height = 544
frames = 124
steps = 50
```

The local transformer is a mixed ConvRot W4A8/INT8 checkpoint with compressed
AdaLN, not arbitrary FP8 weights. The encoder directory must contain Qwen3-VL-4B,
its tokenizer and processor. The first run caches the pinned MiniMaxAI/MiniMax-H3
video VAE and schedulers plus NicoLab28's 4B ClipProj v3.1 adapter (about 10.5 GB
total). Set `clipproj_path` to use a local ridge adapter. Once cached, use
`HF_HUB_OFFLINE=1` to run offline.

The CLI writes one silent H.264 MP4 at 24 fps using `ffmpeg` with `libx264`
on PATH. These two-step examples are smoke tests, not quality settings:

```bash
uv run --extra rocm minimax_fp8_t2v --prompt "A sailboat on a lake" \
  --width 256 --height 256 --steps 2 --seed 42 --output lake.mp4
uv run --extra rocm minimax_fp8_i2v --init-image lake.png --prompt "The boat drifts right" \
  --width 256 --height 256 --steps 2 --seed 42 --output boat.mp4
```

The Python API returns one video as an ordered list of RGB Pillow frames.

```python
from sd_core import MiniMaxPipeline

pipeline = MiniMaxPipeline.from_preset("minimax_fp8")
frames = pipeline.t2v("A sailboat on a lake", seed=42)
edited = pipeline.i2v("The boat drifts right", init_image=frames[0], seed=42)
```

Use dimensions divisible by 32, at least two steps and 124 to 345 frames
in increments of 17. I2V resizes a single starting frame to the target canvas.
The distilled model does not accept CFG or negative prompts. The denoiser
processes audio latents jointly with video, but only video is decoded.

## Spatial maps from an image

The `sd_core/spatial` package groups each map task with its model loader:
Depth Anything 3 (DA3-LARGE) for depth, OpenCV Canny for edges, and OpenPose
for pose. Install the optional task dependencies alongside the selected backend:

```bash
uv sync --extra rocm --extra spatial
# or
uv sync --extra cuda --extra spatial
```

Each command takes one image and writes one map:

```bash
uv run --extra rocm --extra spatial depth_map input.png --output depth.png
uv run --extra rocm --extra spatial canny_edges input.png --output edges.png
uv run --extra rocm --extra spatial pose_map input.png --output pose.png
```

Canny thresholds default to 100 and 200 and can be overridden with
`--low-threshold` and `--high-threshold`. DA3-LARGE is preferred when the
optional `depth_anything_3` runtime is installed. It is not included in the
`spatial` extra because its upstream dependency set pins NumPy below 2 and adds
substantial dependencies. If DA3 is unavailable or fails to load, a warning is
printed and Depth Anything V2 Large is used instead. V2 weights are cached under
`~/.local/share/sd/spatial/depth`; OpenPose reuses the annotator cache at
`~/sd_annotators`. Learned models download on first use when not already cached;
Canny does not require model weights.

```python
from sd_core import canny_edges, depth_map, pose_map

depth = depth_map("input.png")
edges = canny_edges("input.png")
pose = pose_map("input.png")
```

All three Python functions also accept a Pillow image and return one Pillow map.

## Shared upscaling

Family-independent tasks live in [sd_core/tasks](src/sd_core/tasks/).
The public import remains `from sd_core import upscale`.

Use a local Real-ESRGAN x4plus checkpoint. The default path is
`upscalers/RealESRGAN_x4plus.pth` under the same search roots as generation
models. No weights are downloaded. The standalone command takes one or more paths:

```bash
uv run --extra rocm upscale apple.png pear.png --scale 2 --output enlarged.png
uv run --extra rocm flux_fp8_t2i --prompt "A pear" --upscale 2 --output pear.png
```

```python
from sd_core import upscale

images = upscale(["apple.png", "pear.png"], scale=2)
larger = upscale(images[0], model_path="/path/to/RealESRGAN_x4plus.pth")
```

All Flux, Krea and SDXL image generators accept these optional preset fields:

```ini
upscale = 1
upscale_model_path = upscalers/RealESRGAN_x4plus.pth
```

`1` disables the postprocessing step (default). Override per call with
`upscale=2` or `--upscale 2`. A bare `--upscale` selects 4x. Use
`--upscale-model-path` on generators or `--model-path` on the standalone command.
The model runs once per tile at 4x, with Lanczos resizing for other factors.
Outputs are RGB, in input order. The standalone API always returns a list.

## Advanced Workflows

Run these examples from `sd-core` after configuring the
relevant presets above. Set the path to the separate `llm` CLI and choose
your GPU profile once per shell:

```bash
export LLM="$HOME/dev/packages/llm/bin/llm"
GPU=rocm  # or cuda
```

Examples 2-6 need a vision-capable `LLM_MODEL_NAME` preset with `mmproj`.
The LLM daemon can retain GPU memory between calls. If VRAM is tight and
you are the only client, run `"$LLM" --stop-daemon` between stages to
release it. This stops the entire shared router.

### Bash

#### 1. Turn a brief into a reusable SDXL prompt pair

Use a JSON Schema to separate what to draw from what to avoid. Save the
result so you can change the seed or preset without rewriting the brief.
This example uses `jq` to extract both prompts.

```bash
cat > prompts.schema.json <<'JSON'
{
  "type": "object",
  "properties": {
    "prompt": {"type": "string"},
    "negative_prompt": {"type": "string"}
  },
  "required": ["prompt", "negative_prompt"],
  "additionalProperties": false
}
JSON

"$LLM" --schema prompts.schema.json \
  "Write SDXL prompts for a storm-lit lighthouse. Keep the horizon level and exclude boats." \
  > lighthouse.json &&
uv run --extra "$GPU" sdxl_t2i \
  --prompt "$(jq -er .prompt lighthouse.json)" \
  --negative-prompt "$(jq -er .negative_prompt lighthouse.json)" \
  --seed 42 --output lighthouse.png
```

#### 2. Combine a subject and a style reference with Krea

Start with `subject.png` and `style.png`. Ask the vision model to describe
only the visual treatment of the second image. Give Krea both images, keeping
the subject first because it supplies the starting canvas.

```bash
"$LLM" --file style.png \
  "Describe only the palette, lighting and brushwork as one short art direction. Omit the subject." \
  > style.txt &&
uv run --extra "$GPU" krea2_fp8_i2i \
  --init-image subject.png --init-image style.png \
  --prompt "Keep the first image's subject and framing. Apply this treatment: $(cat style.txt)" \
  --strength 0.5 --seed 42 --output restyled.png
```

#### 3. Animate a still with a scene-specific motion prompt

Give the vision model a landscape still (`lake.png`) and ask for motion
rather than a caption. MiniMax uses the same still as its first frame.
Use a source close to 960 x 544 to minimize distortion.

```bash
"$LLM" --file lake.png \
  "Write only a short video prompt. Animate one visible element subtly, keep the camera fixed and introduce no new objects." \
  > motion.txt &&
uv run --extra "$GPU" minimax_fp8_i2v --init-image lake.png \
  --prompt "$(cat motion.txt)" --width 960 --height 544 --seed 42 --output lake.mp4
```

### Python

These examples assume compatible versions of `llm` and `sd-core` are installed
in the same Python environment. Put this helper above any one example in
`workflow.py` and run `python workflow.py`. Example 5 also needs the `spatial`
extra.

```python
import asyncio
from pathlib import Path

from llm import LLMEngine


async def ask(prompt: str, *images: Path) -> str:
    async with LLMEngine() as engine:
        answer = await engine.generate(prompt, files=images, temperature=0)
        return answer.strip()
```

#### 4. Compare Flux edit strengths against the original

Start with a red apple on a table in `apple.png`. Hold the seed and prompt
fixed and ask for a visual comparison, not just a preferred image.

```python
from sd_core import FluxPipeline

flux = FluxPipeline.from_preset("flux_fp8")
source = Path("apple.png")
edits = []
for strength in (0.3, 0.6, 0.9):
    image = flux.i2i(
        "A green apple on the same table, same framing and lighting",
        init_image=source, strength=strength, seed=42,
    )[0]
    path = Path(f"edit-{strength}.png")
    image.save(path)
    edits.append(path)

review = asyncio.run(ask(
    "Image 1 is the original. Edits 2-4 use strengths 0.3, 0.6, 0.9 respectively. "
    "Which turns the apple green while best preserving the table, shadows and framing? "
    "Explain the visible trade-offs.",
    source, *edits,
))
print(review)
```

#### 5. Build annotated reference packs

Put photos in `references/`. Pair each scene description with depth and
edge maps for later inspection. The maps are standalone outputs, not
ControlNet inputs to the generators above.

```python
from sd_core import canny_edges, depth_map

for photo in sorted(Path("references").glob("*.png")):
    folder = Path("packs") / photo.stem
    folder.mkdir(parents=True, exist_ok=True)
    depth_map(photo).save(folder / "depth.png")
    canny_edges(photo).save(folder / "edges.png")
    caption = asyncio.run(ask(
        "Describe the foreground, background, camera angle and lighting separately.",
        photo,
    ))
    (folder / "scene.txt").write_text(caption, encoding="utf-8")
```

#### 6. Select a draft before upscaling

Render three SDXL candidates, ask the vision model to choose against a
specific brief, and spend Real-ESRGAN time only on the selected draft.
Keep the drafts for human review. This requires the upscaler checkpoint above.

```python
from sd_core import SdxlPipeline, upscale

brief = "A white sailboat on a misty lake, boat on the left, empty water on the right"
sdxl = SdxlPipeline.from_preset("sdxl_juggernaut")
drafts = []
for seed in (41, 42, 43):
    path = Path(f"draft-{seed}.png")
    sdxl.t2i(brief, seed=seed, upscale=1)[0].save(path)
    drafts.append(path)

choice = asyncio.run(ask(
    f"Which image best matches this brief: {brief}? Reply with only 1, 2 or 3.",
    *drafts,
))
if choice not in {"1", "2", "3"}:
    raise ValueError(f"Unexpected draft selection: {choice!r}")
winner = drafts[int(choice) - 1]
upscale([winner], scale=2)[0].save(f"{winner.stem}-2x.png")
```