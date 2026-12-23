# Discord farm on OpenCL

`Farm.execute` calls `farm.discord_runner.run_job`, which hands the job to `farm.hybrid.runner.run_job`: every fight of
every class runs on its exact OpenCL kernel (`farm/hybrid/<hero>_cl.py`). The worker nickname, job ID, channel, status,
cancel box and progress protocol stay unchanged; a backend banner is appended to the progress text.

There is no other route (the DirectML path was removed 2026-12-23, the Python fight models before it). If the preflight
finds no OpenCL device or a mismatch with the frozen fixtures, the job stops with the reason instead of falling back.

`start_farm.cmd` uses the checkout's `.venv-dml\Scripts\python.exe` (the folder kept its old name; torch and
torch-directml are not needed in it any more) and fails clearly if it is missing.

**Activation safety:** a source change does NOT reload running bots. Identify the exact bot PID, its data folder and
active jobs before a restart, do not interrupt a farm, and get approval first: a start registers a command, pins the
controls and sends a startup message.
