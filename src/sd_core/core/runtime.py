import os
from configparser import ConfigParser
from contextlib import nullcontext
from pathlib import Path
from threading import Lock

DEFAULT_RUNTIME = Path(os.environ.get(
    "SD_RUNTIME", Path(__file__).resolve().parents[3] / ".config" / "runtime.ini"
))
_lock = Lock()
_initialized = False


def _runtime_flag(key: str) -> bool:
    parser = ConfigParser(interpolation=None)
    if key in os.environ:
        parser.read_dict({"env": {key: os.environ[key]}})
    elif DEFAULT_RUNTIME.is_file():
        with DEFAULT_RUNTIME.open(encoding="utf-8") as source:
            parser.read_file(source)
    return parser.getboolean("env", key, fallback=False)


def moss_llm_offload() -> bool:
    return _runtime_flag("SD_MOSS_LLM_OFFLOAD")


def moss_encoder_cpu_offload() -> bool:
    return _runtime_flag("SD_MOSS_ENCODER_CPU_OFFLOAD")


def moss_full_residency() -> bool:
    return _runtime_flag("SD_MOSS_FULL_RESIDENCY")


def moss_triton() -> bool:
    return _runtime_flag("SD_MOSS_TRITON")


def moss_packed_qkv() -> bool:
    return _runtime_flag("SD_MOSS_PACKED_QKV")


try:
    from sd_instruments.gpu import GPUProfile, gpu_range
except ModuleNotFoundError as exc:
    if exc.name not in {"sd_instruments", "sd_instruments.gpu"}:
        raise
    gpu_range = nullcontext
    GPUProfile = None


def profile_generation(label: str):
    if not _runtime_flag("SD_GPU_PROFILE"):
        return nullcontext()
    if GPUProfile is None:
        raise RuntimeError("SD_GPU_PROFILE requires sd-instruments with GPU profiling support")
    return GPUProfile(label, report=lambda message: print(message, flush=True))


def initialize_runtime() -> None:
    """Configure PyTorch's process-wide TunableOp context before first inference."""
    global _initialized
    with _lock:
        if _initialized:
            return
        import torch

        if torch.version.hip and torch.cuda.is_available() and DEFAULT_RUNTIME.is_file():
            _configure_rocm(DEFAULT_RUNTIME)
        _initialized = True


def _configure_rocm(config: Path) -> None:
    from torch.cuda import tunable

    parser = ConfigParser(interpolation=None)
    with config.open(encoding="utf-8") as source:
        parser.read_file(source)
    if not parser.has_section("rocm"):
        return
    enabled = parser.getboolean("rocm", "tunableop")
    tunable.enable(enabled)
    if tunable.is_enabled() != enabled:
        raise RuntimeError(f"PYTORCH_TUNABLEOP_ENABLED conflicts with {config}")
    if not enabled:
        return

    tuning = parser.getboolean("rocm", "tunableop_tuning")
    path = Path(parser.get("rocm", "tunableop_path")).expanduser()
    if not path.is_absolute() or not path.name:
        raise ValueError(f"tunableop_path must be an absolute or ~/ filename in {config}")

    tunable.write_file_on_exit(False)
    tunable.tuning_enable(tuning)
    if tunable.tuning_is_enabled() != tuning:
        raise RuntimeError(f"PYTORCH_TUNABLEOP_TUNING conflicts with {config}")
    tunable.set_filename(str(path), insert_device_ordinal=True)
    resolved = Path(tunable.get_filename())
    if resolved.is_file():
        if not tunable.read_file():
            raise RuntimeError(f"PyTorch rejected TunableOp results: {resolved}")
    elif tuning:
        resolved.parent.mkdir(parents=True, exist_ok=True)
    else:
        raise FileNotFoundError(f"Missing read-only TunableOp cache: {resolved}")
    tunable.write_file_on_exit(tuning)
