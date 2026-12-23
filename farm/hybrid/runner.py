"""Farm entry of a job: every fight runs on the class's exact OpenCL kernel (farm.hybrid.mage_cl.run_job).

No class has a Python fight model any more, so there is no CPU or DirectML route behind it: a failed preflight
stops the job with the reason.
"""

from __future__ import annotations


def run_job(job: dict, box: dict, tick) -> dict:
    from farm import admission as A
    from farm.hybrid.mage_cl import run_job as opencl_job
    from farm.hybrid.opencl_route import wanted

    job = dict(job, admission_policy=A.policy(job))  # rejects a removed policy before any work
    if not wanted(job):
        raise ValueError(f"{job.get('hero')}/{job.get('spec')}: no OpenCL kernel for this class / spec")
    return opencl_job(job, box, tick)
