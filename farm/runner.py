"""Run a contiguous inclusive range and keep the top 10 DPS builds.

A chunk is always scored as items only. Talents, glyphs and skill points run
when that item DPS enters the top 10 of the same category: Shop + drop against
the overall ten, Shop only against the shop ten, Random drop against the drop
ten. Each category remembers its own ten item-only scores. Until a category
has ten, every chunk of that category is fully scored.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

from farm.cpu import cpu_percent
from farm.paths import atomic_write, data_dir, file_lock
from farm.protocol import grouped, status_text
from farm.space import Space
from farm.switch_off import REPAIR, blocks

_SPACE: Space | None = None
_ITEMS: dict = {}
_SOURCES: dict[str, str] = {}
_HERO = ""
_SPEC = ""
_TARGETS = 1
_BAR = None
_STOP = None
BATCH = 16384
from farm import admission as A

TOP_BARE = 10
BAR_KEYS = ("overall", "shop", "drop")


class ItemBar:
    """The ten best item-only DPS values seen so far, highest first."""

    def __init__(self, scores: list[float] | None = None) -> None:
        self.scores = sorted((float(value) for value in scores or []), reverse=True)[:TOP_BARE]

    def claim(self, bare: float) -> bool:
        bare = float(bare)
        if len(self.scores) >= TOP_BARE and bare <= self.scores[-1]:
            return False
        self.scores.append(bare)
        self.scores.sort(reverse=True)
        del self.scores[TOP_BARE:]
        return True


def bars_for(group: str | None) -> tuple[str, ...]:
    """Shop only and Random drop keep their own item-only top 10. Shop + drop is the overall ten."""
    if group == "shop":
        return ("overall", "shop")
    if group == "drop":
        return ("overall", "drop")
    return ("overall",)


def _as_bars(raw) -> dict[str, list[float]]:
    found = {key: [] for key in BAR_KEYS}
    if isinstance(raw, dict):
        for key in BAR_KEYS:
            found[key] = [float(value) for value in raw.get(key) or []]
        return found
    if isinstance(raw, list):
        found["overall"] = [float(value) for value in raw]
    return found


class CategoryBars:
    """Item-only top 10 remembered separately for Shop + drop, Shop only and Random drop."""

    def __init__(self, raw=None) -> None:
        stored = _as_bars(raw)
        self.bars = {key: ItemBar(stored[key]) for key in BAR_KEYS}

    def claim(self, bare: float, group: str | None) -> bool:
        admitted = False
        for key in bars_for(group):
            if self.bars[key].claim(bare):
                admitted = True
        return admitted

    def snapshot(self) -> dict[str, list[float]]:
        return {key: list(self.bars[key].scores) for key in BAR_KEYS}


def claim_item_bars(bare: float, group: str | None, chunk: int | None = None) -> bool:
    # Standalone fight diagnostics have no farm coordinator/shared gate.
    # Every production run_job initializes validated identity-aware slots below.
    if _BAR is None:
        return True
    slots, lock = _BAR
    A.policy({'admission_policy': slots.get('__policy__')})
    if any(len(slots[k]) < 3 for k in BAR_KEYS):
        raise ValueError('bare-top10 requires validated identity-aware gate state; anonymous legacy thresholds cannot be imported')
    if chunk is None:
        raise ValueError('bare-top10 requires chunk identity')
    with lock:
        before = A.Observations(_observations(slots))
        if not before.claim(chunk, bare, group):
            return False
        for key, rows in before.snapshot().items():
            scores, count, identities = slots[key]
            for i, row in enumerate(rows):
                scores[i], identities[i] = row['dps'], row['chunk']
            count.value = len(rows)
        return True


def _observations(slots):
    return {key: [{'chunk': int(slots[key][2][i]), 'dps': float(slots[key][0][i])}
                  for i in range(slots[key][1].value)]
            for key in BAR_KEYS if len(slots[key]) >= 3}


def item_bar_snapshot(slots, lock):
    with lock:
        return _observations(slots)


REPAIR_STEP = 2048  # sets of one task after items were switched off


def add_one(value: int) -> int:
    return value + 1


def note_span(done_up_to: int, ahead: list[tuple[int, int]], start: int, stop: int) -> int:
    """Mark [start, stop) finished. Later spans sit in ahead until the gap closes."""
    if stop <= start or stop <= done_up_to:
        return done_up_to
    if start < done_up_to:
        start = done_up_to
    ranges = [(left, right) for left, right in ahead if right > done_up_to]
    ranges.append((start, stop))
    ranges.sort()
    merged: list[tuple[int, int]] = []
    for left, right in ranges:
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    index = 0
    while index < len(merged) and merged[index][0] <= done_up_to:
        if merged[index][1] > done_up_to:
            done_up_to = merged[index][1]
        index += 1
    ahead.clear()
    ahead.extend((left, right) for left, right in merged if left >= done_up_to)
    return done_up_to


def note_finished(done_up_to: int, ahead: set[int], index: int) -> int:
    if index < done_up_to or index in ahead:
        return done_up_to
    if index != done_up_to:
        ahead.add(index)
        return done_up_to
    done_up_to += 1
    while done_up_to in ahead:
        ahead.remove(done_up_to)
        done_up_to += 1
    return done_up_to


class Board:
    def __init__(self) -> None:
        self.by_chunk: dict[int, dict] = {}

    def add(self, row: dict) -> None:
        stored = dict(row)
        stored.pop("place", None)
        self.by_chunk[int(stored["chunk"])] = stored
        ranked = sorted(self.by_chunk.values(), key=lambda item: (-item["dps"], item["chunk"]))
        self.by_chunk = {item["chunk"]: item for item in ranked[:A.LIMIT]}

    def trim(self, keep: int) -> None:
        ranked = self.rows()
        self.by_chunk = {item["chunk"]: item for item in ranked[:keep]}

    def rows(self) -> list[dict]:
        return sorted(self.by_chunk.values(), key=lambda item: (-item["dps"], item["chunk"]))

    def best(self) -> float | None:
        found = self.rows()
        if not found:
            return None
        return float(found[0]["dps"])


GROUPS = ("shop_random", "shop", "drop")
GROUP_KEY = {"shop_random": "top_shop_random", "shop": "top_shop", "drop": "top_random"}


def build_group(sources: list[str]) -> str | None:
    """Shop+Random, Shop only, or Random only. Legendaries fit in every list."""
    kinds = {source for source in sources if source != "legendary"}
    if kinds == {"shop", "drop"}:
        return "shop_random"
    if kinds == {"shop"}:
        return "shop"
    if kinds == {"drop"}:
        return "drop"
    return None


class Boards:
    def __init__(self) -> None:
        self.overall = Board()
        self.by_group = {group: Board() for group in GROUPS}

    def add(self, row: dict) -> None:
        self.overall.add(row)
        group = row.get("group")
        if group in self.by_group:
            self.by_group[group].add(row)

    def best(self) -> float | None:
        return self.overall.best()

    def trim(self, keep: int) -> None:
        """Finished run: keep only the best ``keep`` builds of every list (bare-top50 writes the top-20)."""
        self.overall.trim(keep)
        for board in self.by_group.values():
            board.trim(keep)

    def ranked(self, board: Board) -> list[dict]:
        top = []
        for place, row in enumerate(board.rows(), start=1):
            stored = dict(row)
            stored["place"] = place
            top.append(stored)
        return top


def worker_count() -> int:
    raw = os.environ.get("FARM_WORKERS", "").strip()
    if raw:
        return max(1, int(raw))
    cores = os.cpu_count() or 1
    return max(1, cores - 1)


def _checkpoint_path(job_id: str):
    return data_dir() / "checkpoints" / f"{job_id}.json"


def _result_path(job: dict):
    name = (
        f"{job['worker']}-{job['hero']}-{job['spec']}-{job['pool']}-"
        + (f"top{int(job['top'])}-" if job.get("top") else "")
        + f"{job['targets']}-{job['start']}-{job['end']}.json"
    )
    if job.get('search_schema') == A.SCHEMA:
        name = name[:-5] + '-' + A.suffix(job) + '.json'
    return data_dir() / "results" / name


def source_map(items: dict) -> dict[str, str]:
    from sunken_sim.search import LEGENDARIES, shop_codes

    sold = shop_codes()
    found = {}
    for code, item in items.items():
        if code in LEGENDARIES:
            found[code] = "legendary"
        elif str(getattr(item, "tip", "")).startswith("Shop Item") or code in sold:
            found[code] = "shop"
        else:
            found[code] = "drop"
    return found


def init_worker(space: Space, items: dict, sources: dict, hero: str, spec: str, targets: int, bar, stop) -> None:
    global _SPACE, _ITEMS, _SOURCES, _HERO, _SPEC, _TARGETS, _BAR, _STOP
    _SPACE = space
    _ITEMS = items
    _SOURCES = sources
    _HERO = hero
    _SPEC = spec
    _TARGETS = targets
    _BAR = bar
    _STOP = stop
    if bar is not None:
        A.activate(bar[0].get('__policy__'))


def _compact(rows: list[dict]) -> list[dict]:
    boards = Boards()
    for row in rows:
        boards.add(row)
    kept: list[dict] = []
    seen: set[int] = set()
    pools = [boards.overall, *boards.by_group.values()]
    for board in pools:
        for row in board.rows():
            chunk = int(row["chunk"])
            if chunk in seen:
                continue
            seen.add(chunk)
            kept.append(row)
    return kept


def eval_span(start: int, stop: int) -> dict:
    """Score [start, stop) inside this process. Skip rows stay here."""
    from farm.score import finish_sextuple, item_dps

    assert _SPACE is not None
    hits: list[dict] = []
    fights = 0
    errors = 0
    error = ""
    done = start
    for index in range(start, stop):
        if (index & 1023) == 0 and _STOP is not None and _STOP.is_set():
            break
        try:
            item_codes, _talent_codes, _glyph_codes = _SPACE.decode(index)
            equipped = tuple(_ITEMS[code] for code in item_codes)
            sources = [_SOURCES.get(item.rawcode, "drop") for item in equipped]
            group = build_group(sources)
            bare = item_dps(_HERO, _SPEC, _TARGETS, equipped)
            fights += 1
            if not claim_item_bars(bare, group, index):
                done = index + 1
                continue
            dps, talent_codes, glyph_codes, points, extra = finish_sextuple(
                _HERO,
                _SPEC,
                _TARGETS,
                equipped,
                _SPACE.talents,
                _SPACE.glyphs,
                _SPACE.picks_without,
                _SPACE.picks_with,
                _SPACE.glyph_picks,
            )
            fights += extra
            if isinstance(points, dict):
                esc_full = dict(points)
            else:
                crit, potency, luck, mastery = points
                esc_full = {"crit": crit, "potency": potency, "luck": luck, "mastery": mastery}
            hits.append(
                {
                    "dps": dps,
                    "item_dps": bare,
                    "fights": extra + 1,
                    "chunk": index,
                    "group": group,
                    "items": [
                        {"name": item.name, "code": item.rawcode, "source": source}
                        for item, source in zip(equipped, sources)
                    ],
                    "talents": sorted(_SPACE.talent_names.get(code, code) for code in talent_codes),
                    "glyphs": sorted(_SPACE.glyph_names.get(code, code) for code in glyph_codes),
                    "points": esc_full,
                }
            )
        except Exception as exc:
            errors += 1
            if not error:
                error = f"{index}: {exc}"
        done = index + 1
    return {"start": start, "done": done, "fights": fights, "hits": _compact(hits), "errors": errors, "error": error}


def _load_spans(raw) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for item in raw or []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            spans.append((int(item[0]), int(item[1])))
        else:
            spans.append((int(item), int(item) + 1))
    return spans


def _empty_bars() -> dict[str, list[float]]:
    return {key: [] for key in BAR_KEYS}


def _merge_bars(left, right):
    """Idempotent merge of attributed observations; legacy floats are ignored."""
    return A.merge(left, right)


def _job_checkpoint_path(job):
    # Preserve original files and invalid legacy done watermarks byte-for-byte.
    name = job['id']
    if job.get('search_schema') == A.SCHEMA:
        name += '-' + A.suffix(job)
    return _checkpoint_path(name)


def _load_checkpoint(job: dict, boards: Boards) -> tuple[int, list[tuple[int, int]], int, dict[str, list[float]]]:
    path = _job_checkpoint_path(job)
    if not path.exists():
        return int(job["start"]), [], 0, _empty_bars()
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return int(job["start"]), [], 0, _empty_bars()
    if saved.get("search_schema") != A.SCHEMA or not _same_job(saved, job):
        return int(job["start"]), [], 0, _empty_bars()
    rows = list(saved.get("top") or [])
    for row in rows:
        boards.overall.add(row)
    for group, key in GROUP_KEY.items():
        for row in saved.get(key) or []:
            boards.by_group[group].add(row)
            rows.append(row)
    done_up_to = int(saved.get("done_up_to", job["start"]))
    spans: list[tuple[int, int]] = []
    for start, stop in _load_spans(saved.get("ahead")):
        done_up_to = note_span(done_up_to, spans, start, stop)
    return done_up_to, spans, int(saved.get("errors") or 0), A.Observations(saved.get("item_observations")).snapshot()


def _same_job(saved: dict, job: dict) -> bool:
    if A.metadata(saved) != A.metadata(job):
        return False
    for key in ("start", "end", "hero", "spec", "pool", "targets"):
        if str(saved.get(key)) != str(job.get(key)):
            return False
    if str(saved.get("preset") or "") != str(job.get("preset") or ""):
        return False
    # checkpoints keep the item limit as top_n ("top" there is the leaderboard)
    saved_n = saved.get("top_n") if "top_n" in saved else 0
    job_n = job.get("top_n") if "top_n" in job else job.get("top") if not isinstance(job.get("top"), list) else 0
    return int(saved_n or 0) == int(job_n or 0)


def _merge_checkpoint(payload: dict, saved: dict | None) -> dict:
    """Keep the further watermark. A slower process must not roll the file backwards."""
    if not saved:
        return payload
    if not _same_job(saved, payload):
        return payload
    merged = dict(payload)
    watermark = max(int(saved.get('done_up_to') or 0), int(payload.get('done_up_to') or 0))
    spans = []
    for left, right in _load_spans(saved.get('ahead')) + _load_spans(payload.get('ahead')):
        watermark = note_span(watermark, spans, left, right)
    merged['done_up_to'], merged['ahead'] = watermark, [list(s) for s in spans]
    merged["errors"] = max(int(saved.get("errors") or 0), int(payload.get("errors") or 0))
    if payload.get('search_schema') == A.SCHEMA:
        merged['item_observations'] = _merge_bars(saved.get('item_observations'), payload.get('item_observations'))
        merged['item_bar'] = A.Observations(merged['item_observations']).scores()  # display-only compatibility
    else:
        # Legacy snapshots have no identities: preserve the farther snapshot, never concatenate.
        farther = saved if int(saved.get('done_up_to') or 0) > int(payload.get('done_up_to') or 0) else payload
        merged['item_bar'] = _as_bars(farther.get('item_bar'))
    boards = Boards()
    for row in list(saved.get("top") or []) + list(payload.get("top") or []):
        boards.overall.add(row)
    for group, key in GROUP_KEY.items():
        bucket = boards.by_group[group]
        for row in list(saved.get(key) or []) + list(payload.get(key) or []):
            bucket.add(row)
        merged[key] = bucket.rows()
    merged["top"] = boards.overall.rows()
    return merged


def _save_checkpoint(
    job: dict,
    done_up_to: int,
    ahead: list[tuple[int, int]],
    boards: Boards,
    errors: int,
    item_bar: dict[str, list[float]],
) -> None:
    payload = {
        "start": job["start"],
        "end": job["end"],
        "hero": job["hero"],
        "spec": job["spec"],
        "pool": job["pool"],
        "targets": job["targets"],
        "preset": job.get("preset") or "",
        "top_n": int(job.get("top") or 0),
        "done_up_to": done_up_to,
        "ahead": [[left, right] for left, right in ahead],
        "errors": errors,
        "item_bar": A.Observations(item_bar).scores(),
        "item_observations": item_bar,
        **A.metadata(job),
        "top": boards.overall.rows(),
    }
    for group, key in GROUP_KEY.items():
        payload[key] = boards.by_group[group].rows()
    path = _job_checkpoint_path(job)
    try:
        with file_lock(path.with_name(path.name + ".lock")):
            saved = None
            if path.exists():
                try:
                    saved = json.loads(path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    saved = None
            atomic_write(path, json.dumps(_merge_checkpoint(payload, saved), ensure_ascii=False))
    except OSError as exc:
        print(f"checkpoint not written: {exc}", flush=True)


def _write_result(job: dict, boards: Boards, done: int, stopped: bool, errors: int) -> str:
    payload = {
        "worker": job["worker"],
        "hero": job["hero"],
        "spec": job["spec"],
        "pool": job["pool"],
        "targets": job["targets"],
        "start": job["start"],
        "end": job["end"],
        "done": done,
        "stopped": stopped,
        "errors": errors,
        **A.metadata(job),
        **({"hybrid": job["hybrid"]} if "hybrid" in job else {}),
        'global_optimum_proven': False,
        'admission_is_lossless': False,
        'item_admission_complete': False,
        'item_sweep_complete': not stopped and not errors and done >= int(job['end']) - int(job['start']) + 1,
        "about": A.description(job),
        "top": boards.ranked(boards.overall),
        "top_shop_random": boards.ranked(boards.by_group["shop_random"]),
        "top_shop": boards.ranked(boards.by_group["shop"]),
        "top_random": boards.ranked(boards.by_group["drop"]),
    }
    path = _result_path(job)
    atomic_write(path, json.dumps(payload, ensure_ascii=False, indent=2))
    return str(path)


def _sweep(done_up_to: int, ahead: list[tuple[int, int]]) -> int:
    spans: list[tuple[int, int]] = []
    for start, stop in list(ahead):
        done_up_to = note_span(done_up_to, spans, start, stop)
    ahead.clear()
    ahead.extend(spans)
    return done_up_to


def _record_execution(job, payload):
    """Per-worker OpenCL counters in the job's metadata."""
    meta = job.get("hybrid")
    done = payload.get("fire_execution")
    if meta is None or not done:
        return
    paths = meta.setdefault("worker_paths", {})
    paths[done["actual"]] = paths.get(done["actual"], 0) + 1
    if "pid" in done:
        row = meta.setdefault("worker_processes", {}).setdefault(str(done["pid"]), dict(returned_spans=0, gpu_compile_rows=0))
        row.update(actual=done["actual"], engine_state=done.get("engine_state"))
        row["returned_spans"] += 1
        row["gpu_compile_rows"] += int(done.get("gpu_compile_rows", 0))


def run_job(job: dict, box: dict, tick, eval_fn=None, list_fn=None) -> dict:
    """The span scheduler. Without a span scorer a real class goes to its OpenCL kernel, which calls back with one."""
    from farm.protocol import GPU_ONLY
    if (str(job.get('hero', '')).strip().lower() in GPU_ONLY) and eval_fn is None:
        from farm.hybrid.runner import run_job as hybrid_job
        return hybrid_job(job,box,tick)
    from farm.catalog import load

    job = dict(job, admission_policy=A.policy(job))  # reject removed all before I/O/work
    A.activate(job['admission_policy'])
    space, items = load(job["hero"], job["spec"], job["pool"], job.get("preset") or None, job.get("top") or None)
    job = A.configure(job, space, items)
    print('search admission: ' + A.description(job), flush=True)
    start = int(job["start"])
    end_ex = int(job["end"]) + 1
    total = end_ex - start
    boards = Boards()
    done_up_to, ahead, errors, remembered = _load_checkpoint(job, boards)
    done_up_to = _sweep(max(done_up_to, start), ahead)
    ctx = multiprocessing.get_context("spawn")
    lock = ctx.Lock()
    slots = {'__policy__': job['admission_policy']}
    for key, rows in A.Observations(remembered).snapshot().items():
        scores = ctx.Array('d', A.LIMIT)
        identities = ctx.Array('q', A.LIMIT)
        count = ctx.Value('i', len(rows))
        for i, row in enumerate(rows):
            scores[i], identities[i] = row['dps'], row['chunk']
        slots[key] = (scores, count, identities)
    last_tick = 0.0
    started = time.monotonic()
    fights = 0
    # what the run cost, for the time forecast (app/forecast.py); worker seconds are summed over the processes
    timing = {"rows": 0, "fights": 0, "refined": 0, "bare_s": 0.0, "refine_s": 0.0, "first_s": None, "scan_s": 0.0,
              "resumed": done_up_to > start or bool(ahead)}
    window_fights = 0
    window_at = started
    rate = None
    rate_max = None
    rate_min = None

    def finished() -> int:
        return (done_up_to - start) + sum(stop - begin for begin, stop in ahead)

    done_before = finished()  # of an earlier start of this run
    order = blocks(space)
    free = [piece.code for piece in space.pieces[:len(order)]]
    repair_path = data_dir() / REPAIR
    repair = [int(c) for c in json.loads(repair_path.read_text(encoding="utf-8"))] if repair_path.exists() else []

    def items_state() -> dict:
        """The items in the order they finish: once every set of an item is counted it is not seen again."""
        covered = ([(start, done_up_to)] if done_up_to > start else []) + list(ahead)

        def inside(lo: int, hi: int) -> int:
            return sum(max(0, min(hi, stop) - max(lo, begin)) for begin, stop in covered)

        shares = []
        for rows in order:
            size = sum(hi - lo for lo, hi in rows)
            shares.append(sum(inside(lo, hi) for lo, hi in rows) / size if size else 1.0)
        finished = next((i for i, share in enumerate(shares) if share < 1.0), len(shares))
        return {"items": free, "finished": finished, "share": round(shares[finished], 4) if finished < len(shares) else 1.0,
                "forced": list(getattr(space, "forced", ())), "talents": list(space.talents), "glyphs": list(space.glyphs),
                "repair": len(repair)}

    def emit(final: bool = False) -> None:
        nonlocal last_tick, window_fights, window_at, rate, rate_max, rate_min
        now = time.monotonic()
        elapsed = now - started
        span = now - window_at
        if span >= 1 and fights > window_fights:
            rate = (fights - window_fights) / span
            rate_max = rate if rate_max is None else max(rate_max, rate)
            rate_min = rate if rate_min is None else min(rate_min, rate)
            window_fights = fights
            window_at = now
        done = finished()
        remaining = None
        if done > done_before and elapsed > 0 and total > done:
            remaining = elapsed * (total - done) / (done - done_before)
        text = status_text(
            worker=job["worker"],
            hero=job["hero"],
            spec=job["spec"],
            pool=job["pool"],
            targets=int(job["targets"]),
            start=start,
            end=int(job["end"]),
            done=done,
            left=total - done,
            best=boards.best(),
            errors=errors,
            final=final,
            stopped=bool(box.get("stop")) and done < total,
            elapsed=elapsed,
            remaining=remaining,
            rate=rate,
            rate_max=rate_max,
            rate_min=rate_min,
            cpu=cpu_percent(),
            top=job.get("top") or None,
            admission_policy=job["admission_policy"],
        )
        try:
            tick({"scan": items_state()})
            tick(text)
        except Exception as exc:
            print(f"status not updated: {exc}", flush=True)
        if not final:
            _save_checkpoint(job, done_up_to, ahead, boards, errors, item_bar_snapshot(slots, lock))
        print(
            f"{job['worker']} counted {grouped(done)} left {grouped(total - done)} "
            f"best {boards.best() if boards.best() is not None else '-'}",
            flush=True,
        )
        last_tick = time.monotonic()

    if box.get("stop") and finished() == 0:
        return {"path": "", "done": 0, "left": total, "stopped": True, "errors": errors}
    emit()
    if box.get("stop"):
        done = finished()
        path = _write_result(job, boards, done, True, errors)
        emit(final=True)
        return {"path": path, "done": done, "left": total - done, "stopped": True, "errors": errors}
    if done_up_to >= end_ex and not repair:
        boards.trim(A.final_keep(job["admission_policy"]))
        path = _write_result(job, boards, finished(), False, errors)
        emit(final=True)
        return {"path": path, "done": finished(), "left": 0, "stopped": False, "errors": errors}

    sources = source_map(items)
    span = end_ex - done_up_to
    pool_size = max(1, min(int(job.get("pool_workers") or worker_count()), max(span, 1)))
    pending: dict = {}
    shown = 0
    stop_event = ctx.Event()
    span_fn = eval_fn or eval_span

    step = int(job.get("span_rows") or BATCH)
    counted = ([(start, done_up_to)] if done_up_to > start else []) + list(ahead)  # before this start of the run

    def todo():
        """The ranges left, block by block: the items finish one after another (farm.switch_off.blocks)."""
        for rows in order:
            for lo, hi in rows:
                at, hi = max(lo, start), min(hi, end_ex)
                while at < hi:
                    inside = [stop for begin, stop in counted if begin <= at < stop]
                    if inside:
                        at = max(inside)
                        continue
                    stop_at = min([hi, at + step] + [begin for begin, _stop in counted if begin > at])
                    yield at, stop_at
                    at = stop_at

    ranges = todo()

    def submit_more(pool: ProcessPoolExecutor) -> None:
        while len(pending) < pool_size * 2 and not box.get("stop"):
            found = next(ranges, None)
            if found is None:
                break
            pending[pool.submit(span_fn, *found)] = (*found, 0)

    worker_args = (space, items, sources, job["hero"], job["spec"], int(job["targets"]), (slots, lock), stop_event)
    with ProcessPoolExecutor(
        max_workers=pool_size,
        mp_context=ctx,
        initializer=init_worker,
        initargs=worker_args,
    ) as pool:
        if repair:
            if list_fn is None:
                raise RuntimeError("this scorer cannot measure single sets again")
            parts = [pool.submit(list_fn, repair[i:i + REPAIR_STEP]) for i in range(0, len(repair), REPAIR_STEP)]
            whole = True
            while parts:
                if box.get("stop"):
                    stop_event.set()
                ready, parts = wait(parts, timeout=2, return_when=FIRST_COMPLETED)
                parts = list(parts)
                for future in ready:
                    payload = future.result()
                    whole = whole and payload["done"]
                    fights += payload["fights"]
                    errors += payload["errors"]
                    if payload["error"]:
                        print(f"chunk {payload['error']}", flush=True)
                    for row in payload["hits"]:
                        boards.add(row)
                emit()
            if whole:
                emit()  # its checkpoint holds what the sets gave
                repair_path.unlink(missing_ok=True)
                repair = []
        while True:
            if box.get("stop"):
                stop_event.set()
            if not box.get("stop"):
                submit_more(pool)
            if not pending:
                break
            ready, _ = wait(set(pending), timeout=5, return_when=FIRST_COMPLETED)
            if not ready:
                emit()
                continue
            for future in ready:
                start_i, stop_i, attempts = pending.pop(future)
                if future.cancelled():
                    continue
                try:
                    payload = future.result()
                except Exception as exc:
                    if attempts < 1 and not box.get("stop"):
                        pending[pool.submit(span_fn, start_i, stop_i)] = (start_i, stop_i, attempts + 1)
                    else:
                        errors += 1
                        if errors <= 5:
                            print(f"chunk {start_i}: {exc}", flush=True)
                            traceback.print_exc()
                        done_up_to = note_span(done_up_to, ahead, start_i, stop_i)
                    continue
                _record_execution(job, payload)
                if "fire_execution" in payload and job.get("hybrid") is not None:
                    tick({"hybrid": job["hybrid"]})
                fights += int(payload.get("fights") or 0)
                for key in ("refined", "bare_s", "refine_s"):
                    timing[key] += payload.get(key) or 0
                timing["rows"] += int(payload.get("done") or start_i) - start_i
                if timing["first_s"] is None:  # the workers' start: their engines and self-checks
                    timing["first_s"] = round(time.monotonic() - started, 2)
                errors += int(payload.get("errors") or 0)
                if payload.get("error") and errors <= 5:
                    print(f"chunk {payload['error']}", flush=True)
                for row in payload.get("hits") or []:
                    boards.add(row)
                reached = int(payload.get("done") or start_i)
                if reached > start_i:
                    done_up_to = note_span(done_up_to, ahead, start_i, reached)
                if reached < stop_i and not box.get("stop"):
                    pending[pool.submit(span_fn, reached, stop_i)] = (reached, stop_i, 0)
            if time.monotonic() - last_tick >= 5:
                emit()
                shown = finished()
        if shown != finished():
            emit()

    done = finished()
    stopped = bool(box.get("stop")) and done < total
    if not stopped and done >= total:
        boards.trim(A.final_keep(job["admission_policy"]))
    path = _write_result(job, boards, done, stopped, errors)
    emit(final=True)
    _save_checkpoint(job, done_up_to, ahead, boards, errors, item_bar_snapshot(slots, lock))
    timing.update(fights=fights, scan_s=round(time.monotonic() - started, 2), bare_s=round(timing["bare_s"], 2),
                  refine_s=round(timing["refine_s"], 2))
    return {"path": path, "done": done, "left": total - done, "stopped": stopped, "errors": errors, "timing": timing}
