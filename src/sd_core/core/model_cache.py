import gc
import sys
from threading import RLock
from typing import Callable, cast
_lock = RLock()
_active_family: str | None = None
_models: dict[tuple[object, ...], object] = {}


def _collect_unused_memory() -> None:
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def activate_family(family: str) -> None:
    global _active_family
    with _lock:
        if family == _active_family:
            return
        _models.clear()
        _active_family = family
        _collect_unused_memory()


def cached_model[T](
    family: str, key: tuple[object, ...], load: Callable[[], T]
) -> T:
    with _lock:
        activate_family(family)
        if key not in _models:
            stale = [item for item in _models if item[0] == key[0]]
            for item in stale:
                del _models[item]
            if stale:
                _collect_unused_memory()
            _models[key] = load()
        return cast(T, _models[key])


def clear_model_cache() -> None:
    global _active_family
    with _lock:
        _models.clear()
        _active_family = None
        _collect_unused_memory()
