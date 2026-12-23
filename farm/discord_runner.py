"""Discord adapter: preserve string progress/cancel/job identity around the OpenCL metadata.

No Discord calls, credentials, or background jobs here. Farm.execute owns the same
thread, box and status callback as before. Routing never depends on worker nickname.
"""
from __future__ import annotations


def run_job(job: dict, box: dict, tick) -> dict:
    from farm.hybrid.runner import run_job as hybrid_run_job

    backend = "Backend: проверка ядра OpenCL"

    def update(value):
        nonlocal backend
        if isinstance(value, dict):
            info = value.get("hybrid", {})
            backend = (
                f"Backend: OpenCL · {info.get('name')}"
                " · все бои на GPU: голый скан, таланты, глифы, ESC (float64)"
            )
            print(backend, flush=True)
        else:
            # Append, do not replace/reorder the protocol's status/cancel fields.
            tick(str(value) + "\n" + backend)

    return hybrid_run_job(job, box, update)
