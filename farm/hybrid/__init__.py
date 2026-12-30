"""GPU farm path: the exact float64 OpenCL kernels, one per class (farm/hybrid/<hero>_cl.py).

The older DirectML path (batched stat kernel, kind-score engines, guarded ESC algebra) was removed 2026-12-23:
no class has a Python fight model left for it to follow.
"""

HYBRID_WORKER = "local-hybrid"

__all__ = ["HYBRID_WORKER"]

if __import__("os").environ.get("FARM_LIMITS"):  # the app's load limits: before any launch of this process
    from farm.limits import install

    install()
