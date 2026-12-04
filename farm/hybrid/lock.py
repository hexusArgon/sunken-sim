"""Hero/spec pairs that must always use the old CPU sim. Never the GPU path."""

from __future__ import annotations

import os

# Nothing is locked: the Arcane Mage lock went with the Python Mage model (2026-12-04, GPU only now).
CPU_LOCKED: frozenset[tuple[str, str]] = frozenset()
UNLOCK_ENV: dict = {}


def _unlocked(key: tuple[str, str]) -> bool:
    name = UNLOCK_ENV.get(key)
    if not name:
        return False
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no")


def cpu_locked(hero: str, spec: str) -> bool:
    key = (str(hero).strip().lower(), str(spec).strip().lower())
    return key in CPU_LOCKED and not _unlocked(key)


class GpuLocked(RuntimeError):
    pass


def assert_gpu_allowed(hero: str, spec: str) -> None:
    if cpu_locked(hero, spec):
        raise GpuLocked(f"{hero}/{spec} is locked to the CPU sim")