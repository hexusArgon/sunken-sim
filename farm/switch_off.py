"""Items, talents and glyphs switched off in the middle of a run.

A chunk number is the rank of an item set in the space of the run (farm.space). Taking an item out leaves the other sets
in the same order, so every range that is already counted maps to a range of the smaller space and nothing is counted
twice. The checkpoint is rewritten for the new space:
- counted ranges get their new numbers;
- builds and gate rows that hold a switched-off thing are dropped;
- the gate had turned away sets that were good only without them. To fill that hole, every dropped set comes back with each
  other item of the pool in the free slot, and a build that only loses a talent or a glyph comes back as it is; the run
  measures these sets first (repair.json, farm.runner.run_job).
Switching back on is not possible: sets with that item were passed over.
"""
from __future__ import annotations

import json

REPAIR = "repair.json"
REPAIR_MOST = 40000  # sets measured again after one switch


def _start(space) -> tuple[int, tuple[int, int, int]]:
    """Free slots and the legendary / orb / amplifier flags the unranking starts with (farm.forced_pair)."""
    return getattr(space, "free_slots", space.slots), getattr(space, "start_flags", (0, 0, 0))


def _free(space) -> list:
    return space.pieces[:getattr(space, "n_free", len(space.pieces))]


def _after(piece, state: tuple[int, int, int]) -> tuple[int, int, int] | None:
    """The flags once the piece is worn; None when it cannot be worn."""
    leg, orb, amp = state
    if piece.amp:
        return leg, orb, 1
    if piece.kind == "leg":
        return None if leg else (1, orb, amp)
    if piece.kind == "orb":
        return None if orb else (leg, 1, amp)
    return state


def _below(old, new, table_old, table_new, rank: int, kept: list) -> int:
    """Sets of the new table among the first ``rank`` sets of the old one. kept[i]: old piece i stays."""
    pieces = _free(old)
    slots, state = _start(old)
    i = j = found = 0
    while True:
        if rank <= 0:
            return found
        if rank >= old._cell(table_old, i, slots, *state):
            return found + new._cell(table_new, j, slots, *state)
        # 0 < rank < sets from here on, so there is a piece to look at
        piece, stays = pieces[i], kept[i]
        skipped = old._cell(table_old, i + 1, slots, *state)
        if rank <= skipped:
            i, j = i + 1, j + stays
            continue
        rank -= skipped
        found += new._cell(table_new, j + stays, slots, *state)
        if not stays:
            return found  # the rest of the first ``rank`` sets wears the dropped piece
        state = _after(piece, state)
        if piece.kind == "stack" and not piece.amp:
            for count in range(1, slots + 1):
                branch = old._cell(table_old, i + 1, slots - count, *state)
                if rank < branch:
                    slots -= count
                    break
                rank -= branch
                found += new._cell(table_new, j + 1, slots - count, *state)
            else:
                return found
        else:
            slots -= 1
        i, j = i + 1, j + 1


def new_rank(old, new, rank: int) -> int:
    """How many sets of the new space come before set ``rank`` of the old one; for a set that stays it is its new number."""
    have = {p.code for p in new.pieces}
    kept = [p.code in have for p in _free(old)]
    if rank <= old.count_without:
        return _below(old, new, old.dp_without, new.dp_without, rank, kept)
    return new.count_without + _below(old, new, old.dp_with, new.dp_with, rank - old.count_without, kept)


def rank_of(space, codes) -> int | None:
    """The number of an item set (forced items included), None when the space does not hold it."""
    pieces = _free(space)
    left: dict[str, int] = {}
    for code in codes:
        left[code] = left.get(code, 0) + 1
    for code in getattr(space, "forced", ()):
        if left.pop(code, 0) != 1:
            return None
    slots, state = _start(space)
    if sum(left.values()) != slots:
        return None
    index = {p.code: i for i, p in enumerate(pieces)}
    if any(code not in index for code in left):
        return None
    amp = state[2] or any(pieces[index[code]].amp for code in left)
    table, base = (space.dp_with, space.count_without) if amp else (space.dp_without, 0)
    rank = base
    for i in range(max(index[code] for code in left) + 1):
        piece = pieces[i]
        count = left.get(piece.code, 0)
        if not count:
            continue
        rank += space._cell(table, i + 1, slots, *state)
        if count > 1 and (piece.kind != "stack" or piece.amp):
            return None
        state = _after(piece, state)
        if state is None:
            return None
        for n in range(1, count):
            rank += space._cell(table, i + 1, slots - n, *state)
        slots -= count
    return rank


def blocks(space) -> list[list[tuple[int, int]]]:
    """The space by the first piece of the sets: blocks[i] are the ranges of the sets that wear free piece i and none of the
    pieces before it. Counted in this order the pieces finish one after another."""
    slots, state = _start(space)
    out = []
    for i in range(len(_free(space))):
        ranges = []
        for table, base in ((space.dp_without, 0), (space.dp_with, space.count_without)):
            lo, hi = space._cell(table, i + 1, slots, *state), space._cell(table, i, slots, *state)
            if hi > lo:
                ranges.append((base + lo, base + hi))
        out.append(ranges)
    if not slots:
        out = [[(0, space.total)]]
    return out


def convert(job: dict, preset: str) -> dict:
    """The job under the new preset, with its checkpoint and repair.json written. The hero's level is already set."""
    from farm import admission as A
    from farm import runner as R
    from farm.catalog import load, own_parts
    from farm.paths import atomic_write, data_dir

    old_space, old_items = load(job["hero"], job["spec"], job["pool"], job.get("preset") or None, job["top"])
    new_space, new_items = load(job["hero"], job["spec"], job["pool"], preset, job["top"])
    have = {p.code for p in new_space.pieces}
    if not have <= {p.code for p in old_space.pieces} or not set(new_space.talents) <= set(old_space.talents) \
            or not set(new_space.glyphs) <= set(old_space.glyphs):
        raise RuntimeError("a running run can only lose items, talents and glyphs")
    A.activate(A.policy(job))
    was = A.configure(dict(job, admission_policy=A.policy(job)), old_space, old_items)
    boards = R.Boards()
    done, ahead, errors, seen = R._load_checkpoint(was, boards)
    done = R._sweep(max(done, int(job["start"])), ahead)
    spans = ([(0, done)] if done else []) + list(ahead)
    out = dict(job, preset=preset, start=0, end=new_space.total - 1)
    now = A.configure(dict(out, admission_policy=A.policy(out)), new_space, new_items)

    left, moved = 0, []
    for start, stop in spans:
        left = R.note_span(left, moved, new_rank(old_space, new_space, start), new_rank(old_space, new_space, stop))
    talents = {new_space.talent_names.get(c, c) for c in new_space.talents}
    glyphs = {new_space.glyph_names.get(c, c) for c in new_space.glyphs}
    again: dict[int, None] = {}
    lost: dict[tuple, None] = {}
    fresh = R.Boards()
    rows = {int(r["chunk"]): r for b in (boards.overall, *boards.by_group.values()) for r in b.rows()}
    for row in sorted(rows.values(), key=lambda r: -r["dps"]):
        codes = [i["code"] for i in row["items"]]
        if not set(codes) <= have:
            lost[tuple(sorted(codes))] = None
        elif not set(row["talents"]) <= talents or not set(row["glyphs"]) <= glyphs:
            again[rank_of(new_space, codes)] = None
        else:
            fresh.add(dict(row, chunk=rank_of(new_space, codes)))
    gate = {}
    for key, held in seen.items():
        gate[key] = []
        for row in sorted(held, key=lambda r: -r["dps"]):
            codes = old_space.decode(int(row["chunk"]))[0]
            if not set(codes) <= have:
                lost[tuple(sorted(codes))] = None
            else:
                gate[key].append({"chunk": rank_of(new_space, codes), "dps": row["dps"]})
    for codes in lost:
        kept = [c for c in codes if c in have]
        swaps = [kept]
        for _ in range(len(codes) - len(kept)):
            swaps = [s + [p.code] for s in swaps for p in new_space.pieces]
            if len(swaps) * len(lost) > REPAIR_MOST * 4:
                break
        for s in swaps:
            rank = rank_of(new_space, s)
            if rank is not None:
                again.setdefault(rank)
            if len(again) >= REPAIR_MOST:
                break
    # a set that is measured again must pass the gate again
    repair = list(again)
    held = set(repair)
    gate = {k: [r for r in v if r["chunk"] not in held] for k, v in gate.items()}
    R._save_checkpoint(now, left, moved, fresh, errors, gate)
    atomic_write(data_dir() / REPAIR, json.dumps(repair))
    gone = own_parts(preset).get("drop", ())
    print(f"switched off: {', '.join(gone)}; {new_space.total:,} sets instead of {old_space.total:,}, "
          f"{left + sum(b - a for a, b in moved):,} of them counted, {len(repair):,} sets to measure again", flush=True)
    return out
