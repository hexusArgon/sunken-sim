import { useMemo } from "react";
import { useCanvasState } from "cursor/canvas";
import { Catalog, Hero, Summary, conditions, day, foes, num1, plural, span } from "./lib";

const COLORS = ["#58a6ff", "#3fb950", "#d29922", "#f85149", "#a371f7", "#39c5cf", "#db61a2", "#e3b341", "#8b949e", "#56d364", "#ff9a5c", "#79c0ff"];
const POOLS: Array<[string, string]> = [["mixed", "Shop + drop"], ["shop", "Shop"], ["drop", "Drop"]];
const DEFAULT = "5/0/0";

// The main page: Raid Summary of the last finished run of every specialization under the chosen conditions.
export function Home({ cat, runs }: { cat: Catalog; runs: Summary[] | null }) {
  const [pool, setPool] = useCanvasState<string>("home-pool", "mixed");
  const [rawCond, setCond] = useCanvasState<string>("home-conditions", DEFAULT);
  const list = runs ?? [];
  const conds = useMemo(() => {
    const m = new Map<string, Summary>();
    for (const r of list) if (!m.has(conditions(r.settings))) m.set(conditions(r.settings), r);
    return [...m].sort((a, b) => (a[0] === DEFAULT ? -1 : b[0] === DEFAULT ? 1 : a[0].localeCompare(b[0])));
  }, [runs]);
  const cond = conds.some(([c]) => c === rawCond) ? rawCond : conds[0]?.[0] ?? DEFAULT;
  const hero = (id: string) => cat.heroes.find((h) => h.id === id) as Hero;
  const rows = useMemo(() => {
    const last = new Map<string, Summary>();
    // the app's own runs come before the pages made with the older model, then the newest
    for (const r of [...list].sort((a, b) => Number(a.old) - Number(b.old) || b.finished - a.finished)) {
      const key = `${r.hero}/${r.spec}`;
      if (conditions(r.settings) === cond && r.pools[pool] && !last.has(key)) last.set(key, r);
    }
    return [...last.values()].sort((a, b) => b.pools[pool].dps - a.pools[pool].dps);
  }, [runs, cond, pool]);
  const max = Math.max(1, ...rows.map((r) => r.pools[pool].sources.reduce((a, s) => a + s[1], 0)));
  const hasOld = rows.some((r) => r.old);

  return (
    <>
      <h1 className="h1">Sunken City v2.5.2c class sims</h1>
      <div className="note" style={{ marginTop: 4 }}>
        30 seconds · the best build (place 1) of the latest run of each specialization. Click a row to open its builds.
        {hasOld ? " Rows marked “November” were run before the December fixes, so their numbers are outdated." : ""}
      </div>
      <div className="sec">
        <div className="home-head">
          <h2 className="h2">Raid Summary</h2>
          <a className="btn primary" href="#/new">New run</a>
        </div>
        <div className="home-head">
          <div className="pills">
            {POOLS.map(([id, t]) => <button key={id} type="button" className={"pill" + (id === pool ? " active" : "")} aria-pressed={id === pool} onClick={() => setPool(id)}>{t}</button>)}
          </div>
          {conds.length > 1 ? (
            <label className="inline">Conditions{" "}
              <select value={cond} onChange={(e) => setCond(e.target.value)}>
                {conds.map(([c, r]) => <option key={c} value={c}>{foes(r.settings)}</option>)}
              </select>
            </label>
          ) : null}
        </div>
        {runs === null ? <div className="empty">Loading runs…</div> : !rows.length ? (
          <div className="empty">No finished runs with these conditions. <a href="#/new">Start the first one</a></div>
        ) : (
          <div className="chart">
            <div className="srow shead"><div className="rl">Specialization</div><div>Damage by source</div><div className="rv">DPS</div><div className="rv">Run time</div></div>
            {rows.map((r) => {
              const p = r.pools[pool], h = hero(r.hero);
              const total = p.sources.reduce((a, s) => a + s[1], 0) || 1;
              const spec = h.specs.find((s) => s.id === r.spec)?.name ?? r.spec;
              return (
                <a className="srow" key={r.id} href={`#/class/${r.hero}/${r.spec}/${r.id}/${pool}/1`}
                  title={`${r.settings.title ? r.settings.title + "\n" : ""}${r.old ? "November run" : day(r.finished)}\n${p.items.join(", ")}`}>
                  <div className="rl">
                    <span><span style={{ color: cat.palette.spec }}>{spec}</span> <span style={{ color: h.color }}>{h.name}</span></span>
                    <span className="lv">{r.old ? "November" : `top ${r.settings.top}`}</span>
                  </div>
                  <div>
                    <div className="stack">
                      {p.sources.map(([n, v], j) => <div className="dseg" key={n} title={`${n}: ${num1(v)} DPS (${((v / total) * 100).toFixed(1)}%)`} style={{ width: `${(v / max) * 100}%`, background: COLORS[j % COLORS.length] }} />)}
                    </div>
                    <div className="slg">
                      {p.sources.slice(0, 4).map(([n, v], j) => <span key={n}>{j ? " · " : ""}<span className="sw" style={{ background: COLORS[j % COLORS.length] }} />{n} {num1(v)}</span>)}
                      {p.sources.length > 4 ? " · …" : ""}
                    </div>
                  </div>
                  <div className="rv mono">{num1(p.dps)}</div>
                  <div className="rv tm">{span(r.seconds)}</div>
                </a>
              );
            })}
          </div>
        )}
        {rows.length ? <div className="note">{plural(rows.length, "specialization")} · {foes(rows[0].settings)}</div> : null}
      </div>
    </>
  );
}
