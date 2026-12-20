import os
from configparser import ConfigParser
from pathlib import Path
from threading import Lock

DEFAULT_RUNTIME = Path(os.environ.get(
    "SD_RUNTIME", Path(__file__).resolve().parents[3] / ".config" / "runtime.ini"
))
_lock = Lock()
_initialized = False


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
