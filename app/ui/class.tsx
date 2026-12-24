import { useEffect, useMemo, useState } from "react";
import { ClassPage, type Data, type PageConfig, type TipTable } from "./shared/sims-ui";
import { Catalog, POOL_NAME, Settings, Summary, conditions, day, foes, get, itemColor, plural, points, post } from "./lib";

function nameTips(cat: Catalog, hero: string, data: Data): Record<string, [string, string]> {
  const own = cat.nameTips[hero] ?? {};
  const byName: Record<string, string> = {};
  for (const t of Object.values(cat.talents[hero])) byName[t.name] = t.tip;
  for (const i of Object.values(cat.items)) byName[i.name] ??= i.tip;
  for (const g of Object.values(cat.glyphs)) byName[g.name] ??= g.tip;
  const out: Record<string, [string, string]> = {};
  for (const rows of Object.values(data.runs)) for (const run of rows)
    for (const n of [...run.sources.map((s) => s[0]), ...run.actions.map((a) => a[1])]) {
      if (out[n]) continue;
      const base = n.replace(/ \(.*\)$/, "").replace(/^Glyph of /, "");
      if (own[n]) out[n] = own[n];
      else if (cat.abilityTips[base]) out[n] = [base, cat.abilityTips[base]];
      else if (byName[base]) out[n] = [base, byName[base]];
    }
  return out;
}

function describe(cat: Catalog, s: Settings): string[] {
  const name = (c: string) => cat.items[c]?.name ?? cat.talents[s.hero]?.[c]?.name ?? cat.glyphs[c]?.name ?? c;
  const out: string[] = [];
  if (s.add.length) out.push("added: " + s.add.map(name).join(", "));
  if (s.force.length) out.push("always worn: " + s.force.map(name).join(", "));
  if (s.ban.length) out.push("banned: " + s.ban.map(name).join(", "));
  if (s.on.length) out.push("talents and glyphs switched on: " + s.on.map(name).join(", "));
  if (s.off.length) out.push("talents and glyphs switched off: " + s.off.map(name).join(", "));
  if (s.gone.length) out.push("switched off during the run: " + s.gone.map(name).join(", "));
  if (s.level !== 15 || s.esc_points !== null || s.esc.length)
    out.push(`level ${s.level}, ${points(s)} ESC points${s.esc.length ? " into " + cat.esc.filter((e) => s.esc.includes(e.id)).map((e) => e.name).join(", ") : ""}`);
  return out;
}

export function ClassView({ cat, runs, route, onAgain, reload }: {
  cat: Catalog; runs: Summary[]; route: string[]; onAgain: (s: Settings) => void; reload: () => void;
}) {
  const [heroId, specId, runId, pool, place] = route;
  const hero = cat.heroes.find((h) => h.id === heroId);
  const own = runs.filter((r) => r.hero === heroId);
  const specs = hero ? hero.specs.filter((s) => own.some((r) => r.spec === s.id)) : [];
  const spec = specs.find((s) => s.id === specId) ?? specs[0];
  const list = own.filter((r) => r.spec === spec?.id).sort((a, b) => Number(a.old) - Number(b.old) || b.finished - a.finished);
  const run = list.find((r) => r.id === runId) ?? list[0];
  const [data, setData] = useState<{ id: string; data: Data } | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!run) return;
    let on = true;
    setError("");
    get<Data>(`/api/runs/${run.id}`).then((d) => on && setData({ id: run.id, data: d }), (e) => on && setError(e.message));
    return () => { on = false; };
  }, [run?.id]);
  const tables = useMemo(() => hero && {
    talents: Object.values(cat.talents[hero.id]).map((t) => [t.name, t.tip, true]) as TipTable,
    glyphs: Object.values(cat.glyphs).map((t) => [t.name, t.tip, true]) as TipTable,
    items: Object.fromEntries(Object.entries(cat.items).map(([c, i]) => [c, i.tip])),
  }, [cat, hero?.id]);

  if (!hero) return <div className="empty">No such class. <a href="#/">Go to the main page</a></div>;
  if (!run || !tables) return (
    <div className="empty">
      <b style={{ color: hero.color }}>{hero.name}</b> has no finished runs yet. <a href={`#/new/${hero.id}`}>Start a run</a>
    </div>
  );
  if (error) return <div className="empty bad">The report did not open: {error}</div>;
  if (!data || data.id !== run.id) return <div className="empty">Loading the report…</div>;

  const s = run.settings;
  const remove = async () => {
    if (!window.confirm(run.old ? "Remove this old run from the app?" : "Delete this run from the disk? It cannot be restored.")) return;
    try { await post(`/api/runs/${run.id}/remove`); window.location.hash = `#/class/${hero.id}/${spec.id}`; reload(); } catch (e) { setError((e as Error).message); }
  };
  const extra = describe(cat, s);
  const cfg: PageConfig = {
    hero: hero.id, color: hero.color,
    // the other specializations are tabs only: a click opens their last run
    specs: specs.map((x) => ({ id: x.id, title: `${x.name} ${hero.name}`, pill: x.name, data: data.data })),
    talents: tables.talents, glyphs: tables.glyphs, itemTips: tables.items, nameTips: nameTips(cat, hero.id, data.data),
    talentColor: cat.palette.talent, glyphColor: cat.palette.glyph, itemColor: (source) => itemColor(cat, source),
    sourceColor: (n) => {
      const base = n.replace(/ \(.*\)$/, "").replace(/^Glyph of /, "");
      if (/^Items: |^Fire splash|^Damage reflection/.test(n) || Object.values(cat.items).some((i) => i.name.replace(/ \(.*\)$/, "") === base)) return cat.palette.epic;
      if (Object.values(cat.glyphs).some((g) => g.name === base)) return cat.palette.glyph;
      if (Object.values(cat.talents[hero.id]).some((t) => t.name === base)) return cat.palette.talent;
      return n === "Auto attack" ? "#c9d1dc" : cat.nameColors[base] ?? cat.palette.ability;
    },
    start: { spec: spec.id, pool, place: Number(place) || undefined },
    eyebrow: `Sunken City v2.5.2c · level ${data.data.level} · ${foes(s)} · 30 seconds · expected damage`,
    meta: (
      <>
        {s.title ? <b>{s.title} · </b> : null}
        Scan of the top {s.top} items ({POOL_NAME[s.pool]}): {plural(run.done, "item set")}{s.polish ? ", then polishing over all items" : ""} · {run.old ? "November, before the model fixes" : day(run.finished)}
        {extra.map((t) => <div key={t}>{t[0].toUpperCase() + t.slice(1)}</div>)}
      </>
    ),
    tools: (
      <div className="run-tools">
        {list.length > 1 ? (
          <label className="inline">Run{" "}
            <select value={run.id} onChange={(e) => { window.location.hash = `#/class/${hero.id}/${spec.id}/${e.target.value}`; }}>
              {list.map((r) => <option key={r.id} value={r.id}>{r.old ? "November" : day(r.finished)} · top {r.settings.top} · {foes(r.settings)}{r.settings.title ? ` · ${r.settings.title}` : ""}</option>)}
            </select>
          </label>
        ) : null}
        <button type="button" className="btn" onClick={() => onAgain(s)}>Reuse settings</button>
        <button type="button" className="btn danger" onClick={remove}>{run.old ? "Remove" : "Delete"}</button>
      </div>
    ),
    onSpec: (to) => { window.location.hash = `#/class/${hero.id}/${to}`; },
    onView: (_spec, toPool, toPlace) => {
      const next = `#/class/${hero.id}/${spec.id}/${run.id}/${toPool}/${toPlace}`;
      if (window.location.hash !== next) window.history.replaceState(null, "", next);
    },
  };
  return <ClassPage key={`${run.id}/${conditions(s)}`} cfg={cfg} />;
}
