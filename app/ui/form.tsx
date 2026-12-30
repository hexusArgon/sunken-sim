import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { useCanvasState } from "cursor/canvas";
import { Wc3Name } from "./shared/sims-ui";
import { Catalog, DEFAULTS, Gains, itemColor, points, POOL_NAME, Plan, Preview, Settings, Speed, about, get, plural, post } from "./lib";

import { TimeCard } from "./time";

// What every class has of its own: items, talents, glyphs, ESC. A specialization follows its class until it gets a list too.
// The rest of the form is common to the chosen runs.
const OWN = ["add", "force", "ban", "on", "off", "esc", "esc_points"] as const;
type Own = Pick<Settings, (typeof OWN)[number]>;
type Common = Omit<Settings, "hero" | "spec" | keyof Own>;
export type Draft = Common & { picks: string[]; own: Record<string, Own> }; // picks: "hero/spec"; own: by "hero" or "hero/spec"
type View = Common & Own & { picks: string[] }; // the form as one class sees it
const halves = (s: Common & Own): [Common, Own] => {
  const own = Object.fromEntries(OWN.map((k) => [k, s[k]])) as Own;
  return [Object.fromEntries(Object.entries(s).filter(([k]) => !(k in own))) as Common, own];
};
const [COMMON, BLANK] = halves(DEFAULTS);
const ownOf = (d: Draft, hero: string): Own => ({ ...BLANK, ...d.own[hero] });
const listOf = (d: Draft, pick: string): Own => (d.own[pick] ? { ...BLANK, ...d.own[pick] } : ownOf(d, pick.split("/")[0]));
const changed = (own: Own) => OWN.some((k) => JSON.stringify(own[k]) !== JSON.stringify(BLANK[k]));
export const emptyDraft = (): Draft => ({ ...COMMON, picks: [], own: {} });
// A draft saved before every class had its own lists: they go to each of its classes.
export const oldDraft = (d: Partial<Common & Own> & { picks?: string[] }): Draft => {
  const { picks = [], ...rest } = d, [common, own] = halves({ ...DEFAULTS, ...rest });
  return { ...common, picks, own: changed(own) ? Object.fromEntries(picks.map((p) => [p.split("/")[0], own])) : {} };
};
export const draftOf = (s: Settings, cat: Catalog): Draft => {
  const { hero, spec, ...rest } = s;
  // what was switched off half-way is left out from the start
  const items = rest.gone.filter((c) => cat.items[c]), small = rest.gone.filter((c) => !cat.items[c]);
  return oldDraft({ ...rest, gone: [], ban: [...rest.ban, ...items], add: rest.add.filter((c) => !items.includes(c)), off: [...rest.off, ...small], on: rest.on.filter((c) => !small.includes(c)), picks: [`${hero}/${spec}`] });
};

function NumberField({ label, hint, value, min, max, step = 1, onChange }: {
  label: string; hint?: ReactNode; value: number; min: number; max: number; step?: number; onChange: (v: number) => void;
}) {
  const [text, setText] = useState(String(value));
  useEffect(() => setText(String(value)), [value]);
  const n = Number(text);
  const bad = text.trim() === "" || !Number.isInteger(n) || n < min || n > max;
  const put = (v: number) => onChange(Math.min(max, Math.max(min, v)));
  return (
    <label className={"field" + (bad ? " bad" : "")}>
      <span className="field-l">{label}</span>
      <span className="stepper">
        <button type="button" aria-label={`${label}: less`} onClick={() => put(value - step)} disabled={value <= min}>−</button>
        <input inputMode="numeric" value={text} onChange={(e) => { setText(e.target.value); const v = Number(e.target.value); if (e.target.value.trim() && Number.isInteger(v) && v >= min && v <= max) onChange(v); }}
          onBlur={() => setText(String(value))} />
        <button type="button" aria-label={`${label}: more`} onClick={() => put(value + step)} disabled={value >= max}>+</button>
      </span>
      <span className="field-h">{bad ? `From ${min} to ${max}` : hint}</span>
    </label>
  );
}

function Switch({ label, hint, on, onChange }: { label: string; hint?: ReactNode; on: boolean; onChange: (v: boolean) => void }) {
  return (
    <label className="switch">
      <input type="checkbox" checked={on} onChange={(e) => onChange(e.target.checked)} />
      <span><span className="switch-l">{label}</span>{hint ? <span className="field-h">{hint}</span> : null}</span>
    </label>
  );
}

const SRC: Record<string, string> = { shop: "Shop", drop: "Drop", legendary: "Legendary" };
const pct = (v: number) => `${v > 0 ? "+" : ""}${v.toFixed(Math.abs(v) < 10 ? 1 : 0)}%`;
const split = (pick: string) => pick.split("/") as [string, string];
type Lists = "add" | "force" | "ban";

// Items of one class with their place in the run: added, always worn, left out.
function Items({ cat, draft, set, preview, title }: { cat: Catalog; draft: View; set: (d: Partial<Own>) => void; preview: Preview | null; title: ReactNode }) {
  const [text, setText] = useState("");
  const [src, setSrc] = useState("all");
  const [out, setOut] = useState(false);
  const [sort, setSort] = useCanvasState<string>("form-item-sort", "gain");
  const picks = draft.picks.join();
  // every level and number of targets has its own table; the last one stays while the next is loading
  const [gains, setGains] = useState<Gains>({});
  useEffect(() => {
    let live = true;
    get<Gains>(`/api/gains?level=${draft.level}&targets=${draft.targets}`).then((g) => { if (live) setGains(g); }, () => {});
    return () => { live = false; };
  }, [draft.level, draft.targets]);
  const rows = useMemo(() => {
    const codes = cat.heroItems[split(draft.picks[0])[0]];
    // gain of the item alone, the average of the chosen specializations
    const at = draft.picks.map((p) => { const [h, s] = split(p); return { h, i: cat.heroes.find((x) => x.id === h)!.specs.findIndex((x) => x.id === s) }; });
    return codes.map((code) => {
      const known = at.map(({ h, i }) => gains[h]?.[code]?.[i]).filter((v) => v !== undefined);
      return { code, ...cat.items[code], gain: known.length ? known.reduce((x, y) => x + y, 0) / known.length : null };
    });
  }, [cat, picks, gains]);
  const byGain = sort === "gain";
  const pool = new Set(preview?.items ?? []);
  const needle = text.trim().toLowerCase();
  const found = rows.filter((r) => (!needle || r.name.toLowerCase().includes(needle) || r.code.toLowerCase() === needle || r.tip.toLowerCase().includes(needle))
    && (src === "all" || r.source === src) && (!out || !pool.has(r.code)))
    .sort((a, b) => (byGain ? (b.gain ?? -1e9) - (a.gain ?? -1e9) : 0) || a.name.localeCompare(b.name));
  const toggle = (key: Lists, code: string) => {
    const next = { add: draft.add.filter((c) => c !== code), force: draft.force.filter((c) => c !== code), ban: draft.ban.filter((c) => c !== code) };
    if (!draft[key].includes(code)) next[key] = [...next[key], code];
    set(next);
  };
  const info = (code: string) => cat.items[code] ?? { name: code, tip: "" };
  const chips = (key: Lists, title: string, empty: string) => (
    <div className="zone">
      <div className="zone-t">{title}</div>
      {draft[key].length ? (
        <div className="chips">
          {draft[key].map((c) => (
            <span className={"chip pick-" + key} key={c}>
              <Wc3Name name={info(c).name} tip={info(c).tip} color={itemColor(cat, cat.items[c]?.source ?? "")} />
              <button type="button" aria-label={`Remove ${info(c).name}`} onClick={() => toggle(key, c)}>×</button>
            </span>
          ))}
        </div>
      ) : <div className="muted small">{empty}</div>}
    </div>
  );
  return (
    <section className="card">
      <div className="card-head">
        <h2 className="card-title">{title}Items</h2>
        <div className="card-aside muted small">Your changes to the top {draft.top}</div>
      </div>
      <div className="zones">
        {chips("add", "Added to the scan", "These items are scanned even if they are outside the top.")}
        {chips("force", "Always worn", "These items are in every build, up to five.")}
        {chips("ban", "Banned", "These items are never used.")}
      </div>
      <div className="picker-bar">
        <input type="search" value={text} placeholder="Name or tooltip text" aria-label="Search items" onChange={(e) => setText(e.target.value)} />
        <label className="inline">Sort{" "}
          <select value={sort} onChange={(e) => setSort(e.target.value)}>
            <option value="gain">By damage gain</option><option value="name">Alphabetically</option>
          </select>
        </label>
        <select value={src} onChange={(e) => setSrc(e.target.value)} aria-label="Item source">
          <option value="all">All sources</option><option value="shop">Shop</option><option value="drop">Drop</option><option value="legendary">Legendary</option>
        </select>
        {preview ? <label className="inline"><input type="checkbox" checked={out} onChange={(e) => setOut(e.target.checked)} /> only outside the scan</label> : null}
      </div>
      <div className="picker" role="list">
        {found.map((r) => (
          <div className="picker-row" role="listitem" key={r.code}>
            <span className="picker-name"><Wc3Name name={r.name} tip={r.tip} color={itemColor(cat, r.source)} /></span>
            <span className="num mono">{r.gain === null ? "" : pct(r.gain)}</span>
            <span><span className={"src src-" + r.source}>{SRC[r.source]}</span></span>
            <span className="muted small">{pool.has(r.code) ? "in the scan" : ""}</span>
            <span className="picker-act">
              <button type="button" className={draft.add.includes(r.code) ? "on add" : ""} aria-pressed={draft.add.includes(r.code)} onClick={() => toggle("add", r.code)}>Add</button>
              <button type="button" className={draft.force.includes(r.code) ? "on force" : ""} aria-pressed={draft.force.includes(r.code)} disabled={r.kind === "stack"}
                title={r.kind === "stack" ? "This item can be worn several times, so it cannot be always worn" : undefined} onClick={() => toggle("force", r.code)}>Always worn</button>
              <button type="button" className={draft.ban.includes(r.code) ? "on ban" : ""} aria-pressed={draft.ban.includes(r.code)} onClick={() => toggle("ban", r.code)}>Ban</button>
            </span>
          </div>
        ))}
        {!found.length ? <div className="empty">Nothing found.</div> : null}
      </div>
      <div className="muted small picker-note">
        The percentage is the damage gain of the item alone on a hero with no other items at level {draft.level} against {plural(draft.targets, "target")}{draft.picks.length > 1 ? ", averaged over the chosen specializations" : ""}.
      </div>
    </section>
  );
}

// One group of checkboxes: the talents of a class, or the glyphs.
function Group({ cat, title, color, codes, picks, draft, set }: {
  cat: Catalog; title: string; color?: string; codes: Record<string, { name: string; tip: string }>; picks: string[]; draft: View; set: (d: Partial<Own>) => void;
}) {
  const pay = (p: string, code: string) => { const [h, s] = split(p); return cat.pays[h][s][code]; };
  const nameOf = (h: string, c: string) => cat.items[c]?.name ?? cat.talents[h]?.[c]?.name ?? cat.glyphs[c]?.name ?? c;
  const rows = Object.entries(codes).map(([code, x]) => {
    const own = picks.filter((p) => pay(p, code)); // Beastfury is not for every specialization
    const usual = own.filter((p) => pay(p, code)[0] > 0).length;
    const used = draft.off.includes(code) ? 0 : draft.on.includes(code) ? own.length : usual;
    const best = own.map((p) => ({ p, gain: pay(p, code)[0], by: pay(p, code)[1], few: pay(p, code)[2] })).sort((a, b) => Number(!a.by) * a.gain - Number(!b.by) * b.gain || a.gain - b.gain).pop();
    return { code, ...x, own, usual, used, best };
  }).filter((r) => r.own.length).sort((a, b) => Number(!b.best!.by) * b.best!.gain - Number(!a.best!.by) * a.best!.gain || b.best!.gain - a.best!.gain || a.name.localeCompare(b.name));
  const all = rows.map((r) => r.code);
  const change = (part: typeof rows, on: boolean) => {
    const gone = new Set(part.map((r) => r.code));
    set({
      on: [...draft.on.filter((c) => !gone.has(c)), ...(on ? part.filter((r) => r.usual < r.own.length).map((r) => r.code) : [])],
      off: [...draft.off.filter((c) => !gone.has(c)), ...(on ? [] : part.filter((r) => r.usual > 0).map((r) => r.code))],
    });
  };
  const count = rows.filter((r) => r.used).length;
  const level = draft.level, need = title === "Glyphs" ? (level < 3 ? 1 : level < 6 ? 2 : 3) : Math.max(1, Math.min(3, Math.floor(level / 2)));
  const same = !all.some((c) => draft.on.includes(c) || draft.off.includes(c));
  return (
    <div className="choice">
      <div className="choice-head">
        <h3 className="h3" style={{ color }}>{title}</h3>
        <span className={"small " + (count < need ? "bad" : "muted")}>{count} of {rows.length}{count < need ? `, at least ${need} needed` : ""}</span>
        <button type="button" className="linkbtn" onClick={() => change(rows, true)} disabled={count === rows.length && rows.every((r) => r.used === r.own.length)}>All</button>
        <button type="button" className="linkbtn" onClick={() => change(rows, false)} disabled={!count}>None</button>
        <button type="button" className="linkbtn" onClick={() => set({ on: draft.on.filter((c) => !all.includes(c)), off: draft.off.filter((c) => !all.includes(c)) })} disabled={same}>Default</button>
      </div>
      <div className="checks">
        {rows.map((r) => {
          const b = r.best!, many = r.own.length > 1;
          return (
            <label className="check" key={r.code}>
              <input type="checkbox" checked={r.used === r.own.length} ref={(el) => { if (el) el.indeterminate = r.used > 0 && r.used < r.own.length; }} onChange={() => change([r], r.used < r.own.length)} />
              <span className="check-name"><Wc3Name name={r.name} tip={r.tip} color={cat.glyphs[r.code] ? cat.palette.glyph : cat.palette.talent} /></span>
              <span className="muted small check-gain">{b.gain <= 0 ? "no damage" : `${many ? "up to " : ""}${b.gain < 0.05 ? "+<0.1%" : pct(b.gain)}${b.by ? ` with ${nameOf(split(b.p)[0], b.by)}` : ""}${b.few ? `, ${plural(b.few, "target")}` : ""}`}</span>
            </label>
          );
        })}
      </div>
    </div>
  );
}

// ESC points of one class: how many, and the stats the run may put them into. The number follows the level until it is typed in.
function Esc({ cat, draft, set, title }: { cat: Catalog; draft: View; set: (d: Partial<Own>) => void; title: ReactNode }) {
  const all = cat.esc.map((e) => e.id), open = draft.esc.length ? draft.esc : all, own = draft.esc_points !== null, level = draft.level;
  const flip = (id: string) => { const next = open.includes(id) ? open.filter((x) => x !== id) : all.filter((x) => x === id || open.includes(x)); set({ esc: next.length === all.length ? [] : next }); };
  return (
    <section className="card">
      <div className="card-head">
        <h2 className="card-title">{title}ESC points</h2>
        <div className="card-aside muted small">Points go only into the checked stats</div>
      </div>
      <div className="fields">
        <NumberField label="Points to spend" value={points(draft)} min={0} max={220} onChange={(v) => set({ esc_points: v === 2 * level ? null : v })}
          hint={own ? <button type="button" className="linkbtn small" onClick={() => set({ esc_points: null })}>Back to 2 × level = {2 * level}</button> : "2 × level"} />
      </div>
      <div className="choice-head">
        <h3 className="h3">Stats to sim</h3>
        <span className={"small " + (points(draft) > 20 * open.length ? "bad" : "muted")}>{open.length} of {all.length}, up to 20 points in each</span>
        <button type="button" className="linkbtn" disabled={open.length === all.length} onClick={() => set({ esc: [] })}>All</button>
      </div>
      <div className="checks esc">
        {cat.esc.map((e) => (
          <label className="check" key={e.id}>
            <input type="checkbox" checked={open.includes(e.id)} disabled={open.length === 1 && open[0] === e.id} onChange={() => flip(e.id)} />
            <span className="check-name">{e.name}</span><span className="muted small check-gain">{e.tip} per point</span>
          </label>
        ))}
      </div>
    </section>
  );
}

// Talents and glyphs of one class. Those that add any damage are on by default.
function Choice({ cat, draft, set, title }: { cat: Catalog; draft: View; set: (d: Partial<Own>) => void; title: ReactNode }) {
  return (
    <section className="card">
      <div className="card-head">
        <h2 className="card-title">{title}Talents and glyphs</h2>
        <div className="card-aside muted small">Only the checked ones are simmed</div>
      </div>
      <div className="muted small picker-note">Checked by default: everything that adds damage on its own or together with one item, talent or glyph.{draft.picks.length > 1 ? " A dash means that it is on for some of the chosen specializations." : ""}</div>
      <Group cat={cat} title="Talents" codes={cat.talents[split(draft.picks[0])[0]]} picks={draft.picks} draft={draft} set={set} />
      <Group cat={cat} title="Glyphs" codes={cat.glyphs} picks={draft.picks} draft={draft} set={set} />
    </section>
  );
}

export function Form({ cat, draft, setDraft, onStarted, busy }: { cat: Catalog; draft: Draft; setDraft: (d: Draft) => void; onStarted: () => void; busy: boolean }) {
  const [plan, setPlan] = useState<Plan | null>(null);
  const [speed, setSpeed] = useState<Speed | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [counting, setCounting] = useState(false);
  const [error, setError] = useState("");
  const [other, setElse] = useState(""); // what is wrong with a class that is not open
  const [sending, setSending] = useState(false);
  const set = (d: Partial<Draft>) => setDraft({ ...draft, ...d });
  const { picks, own: _own, ...common } = draft;
  const jobs = picks.map((p) => { const [hero, spec] = split(p); return { hero, spec, ...common, ...listOf(draft, p) }; });
  // the class whose items, talents, glyphs and ESC are open
  const [open, setOpen] = useState("");
  const classes = cat.heroes.filter((h) => picks.some((p) => split(p)[0] === h.id));
  const cls = classes.find((h) => h.id === open) ?? classes[0];
  const mine = cls ? cls.specs.map((s) => `${cls.id}/${s.id}`).filter((p) => picks.includes(p)) : [];
  // the open list: the class's ("") or one specialization's
  const [spec, setSpec] = useState("");
  const pick = mine.includes(spec) ? spec : mine.length === 1 && draft.own[mine[0]] ? mine[0] : "";
  const follow = mine.filter((p) => !draft.own[p]), split2 = mine.length > 1 || Boolean(pick); // who uses the class's list
  const list = pick ? listOf(draft, pick) : cls ? ownOf(draft, cls.id) : BLANK;
  const view: View | null = cls ? { ...common, ...list, picks: pick ? [pick] : follow.length ? follow : mine } : null;
  const setOwn = (d: Partial<Own>) => set({ own: { ...draft.own, [pick || cls!.id]: { ...list, ...d } } });
  const without = (gone: (key: string) => boolean) => set({ own: Object.fromEntries(Object.entries(draft.own).filter(([k]) => !gone(k))) });
  const touched = (hero: string) => Object.entries(draft.own).some(([k, own]) => k === hero ? changed(own) : split(k)[0] === hero && picks.includes(k));
  const specName = (p: string) => cls!.specs.find((s) => `${cls!.id}/${s.id}` === p)!.name;
  const copy = () => {
    const from = list, glyph = (c: string) => Boolean(cat.glyphs[c]);
    set({ own: { ...draft.own, ...Object.fromEntries(classes.filter((h) => h.id !== cls!.id).map((h) => {
      const to = ownOf(draft, h.id), wears = (c: string) => cat.heroItems[h.id].includes(c);
      return [h.id, { ...from, add: from.add.filter(wears), force: from.force.filter(wears), ban: from.ban.filter(wears),
        on: [...to.on.filter((c) => !glyph(c)), ...from.on.filter(glyph)], off: [...to.off.filter((c) => !glyph(c)), ...from.off.filter(glyph)] }];
    })) } });
  };
  const toggle = (keys: string[]) => {
    const all = keys.every((k) => picks.includes(k));
    if (!all) setOpen(split(keys[0])[0]);
    set({ picks: all ? picks.filter((p) => !keys.includes(p)) : [...new Set([...picks, ...keys])] });
  };
  // the size of the open class's first run, and whether its settings are accepted
  const lead = view?.picks[0] ?? "";
  const first = jobs[picks.indexOf(lead)];
  const key = JSON.stringify([lead, view && { ...view, title: "", picks: [] }]);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    setError("");
    if (!first) { setPreview(null); return; }
    const stop = new AbortController();
    const timer = window.setTimeout(() => {
      setCounting(true);
      post<Preview>("/api/preview", first, stop.signal).then((p) => { setPreview(p); setCounting(false); },
        (e) => { if (stop.signal.aborted) return; setPreview(null); setCounting(false); setError((e as Error).message); });
    }, 350);
    return () => { window.clearTimeout(timer); stop.abort(); };
  }, [key]);
  // speeds change while samples are taken and after every run
  useEffect(() => {
    let on = true;
    const ask = () => get<Speed>("/api/speed").then((s) => { if (on) setSpeed((old) => (JSON.stringify(old) === JSON.stringify(s) ? old : s)); }, () => {});
    ask();
    const timer = window.setInterval(ask, 2000);
    return () => { on = false; window.clearInterval(timer); };
  }, []);
  // the first spec's size is known first: the others are close to it
  const planKey = JSON.stringify([picks, { ...common, title: "" }, picks.map((p) => listOf(draft, p)), preview?.total, speed?.known, speed?.runs, speed?.measuring, speed?.limits]);
  useEffect(() => {
    if (!jobs.length) { setPlan(null); setElse(""); return; }
    if (!preview) return;
    const stop = new AbortController();
    post<Plan>("/api/forecast", jobs, stop.signal).then((p) => { setPlan(p); setElse(""); }, (e) => { if (!stop.signal.aborted) { setPlan(null); setElse((e as Error).message); } });
    return () => stop.abort();
  }, [planKey]);
  const measure = () => { post("/api/measure", jobs).catch((e) => setError((e as Error).message)); };
  // the very first time there is nothing to estimate from: take one sample without asking
  const tried = useRef(false);
  useEffect(() => {
    if (!tried.current && !busy && preview && picks.length && speed && !speed.known.length && !speed.measuring && !speed.note) {
      tried.current = true;
      post("/api/measure", jobs.slice(0, 1)).catch(() => {});
    }
  }, [preview, speed, busy]);
  const start = async () => {
    setSending(true);
    setError("");
    try { await post("/api/queue", jobs); onStarted(); } catch (e) { setError((e as Error).message); }
    setSending(false);
  };
  const all = cat.heroes.flatMap((h) => h.specs.map((s) => `${h.id}/${s.id}`));
  const name = (p: string) => { const [h, s] = p.split("/"); const hero = cat.heroes.find((x) => x.id === h)!; return `${hero.specs.find((x) => x.id === s)!.name} ${hero.name}`; };

  const wrong = error || other;
  const talents = Math.max(1, Math.min(3, Math.floor(draft.level / 2))), glyphs = draft.level < 3 ? 1 : draft.level < 6 ? 2 : 3;
  const label = cls && (classes.length > 1 || split2) ? <><span style={{ color: cls.color }}>{pick ? `${specName(pick)} ` : ""}{cls.name}</span> · </> : null;

  return (
    <div className="form" ref={box}>
      <h1 className="h1">New run</h1>
      <section className="card">
        <div className="card-head">
          <h2 className="card-title">Who to sim</h2>
          <div className="card-aside">
            <button type="button" className="linkbtn" onClick={() => set({ picks: picks.length === all.length ? [] : all })}>{picks.length === all.length ? "Clear all" : `All ${all.length}`}</button>
            {picks.length && picks.length < all.length ? <> · <button type="button" className="linkbtn" onClick={() => set({ picks: [] })}>Clear</button></> : null}
          </div>
        </div>
        <div className="classes">
          {cat.heroes.map((h) => (
            <div className="class-row" key={h.id} style={{ ["--cls" as any]: h.color }}>
              <button type="button" className="class-name" title="All specializations of the class" onClick={() => toggle(h.specs.map((s) => `${h.id}/${s.id}`))}>{h.name}</button>
              <div className="class-specs">
                {h.specs.map((s) => {
                  const k = `${h.id}/${s.id}`, on = picks.includes(k);
                  return <button type="button" key={k} aria-pressed={on} className={"spec-btn" + (on ? " on" : "")} onClick={() => toggle([k])}>{s.name}</button>;
                })}
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="card">
        <div className="card-head"><h2 className="card-title">Fight</h2></div>
        <div className="fields">
          <NumberField label="Targets" value={draft.targets} min={1} max={10} onChange={(targets) => set({ targets })} hint="From 1 to 10. Each number has its own top items" />
          <div className="field">
            <span className="field-l">Target type</span>
            <span className="seg">
              <button type="button" aria-pressed={!draft.boss} className={"seg-btn" + (draft.boss ? "" : " on")} onClick={() => set({ boss: false })}>Ordinary mobs</button>
              <button type="button" aria-pressed={draft.boss} className={"seg-btn" + (draft.boss ? " on" : "")} onClick={() => set({ boss: true })}>Bosses</button>
            </span>
            <span className="field-h">{draft.boss ? "Items give their bonuses against bosses" : "Item bonuses against bosses are not counted"}</span>
          </div>
          <NumberField label="Hero level" value={draft.level} min={1} max={15} onChange={(level) => set({ level })} hint={`${talents} talent${talents > 1 ? "s" : ""} and ${glyphs} glyph${glyphs > 1 ? "s" : ""}, as in the map`} />
          <Switch label="Moving hero" on={draft.moving} onChange={(moving) => set({ moving })} hint="Item bonuses for moving are active" />
        </div>
        <div className="muted small">The fight lasts 30 seconds.{draft.level < 15 ? " Abilities stay at rank 1 at every level, and every ability counts as learned, even where a low-level hero would not have the points for it." : ""}</div>
      </section>

      <section className="card">
        <div className="card-head"><h2 className="card-title">Scan</h2></div>
        <div className="fields">
          <NumberField label="Items in the scan" value={draft.top} min={10} max={250} step={10} onChange={(top) => set({ top })} hint={draft.polish ? "The best by damage in a single slot. Polishing tries the rest of the class's items" : "The best by damage in a single slot. Without polishing nothing else is tried, take more"} />
          <div className="field">
            <span className="field-l">Item pool</span>
            <span className="seg">
              {Object.entries(POOL_NAME).map(([id, t]) => <button type="button" key={id} aria-pressed={draft.pool === id} className={"seg-btn" + (draft.pool === id ? " on" : "")} onClick={() => set({ pool: id })}>{t}</button>)}
            </span>
            <span className="field-h">The legendary is in every pool</span>
          </div>
          <Switch label="Polishing" on={draft.polish} onChange={(polish) => set({ polish })} hint="After the scan, the best builds and a build around every item of the class try swaps over all items and the checked talents and glyphs" />
          <Switch label="Use the processor too" on={draft.cpu} onChange={(cpu) => set({ cpu })} hint="It counts a part of the scan next to the graphics card. Same numbers, sooner. How much of it may be used: Load limits on the left" />
        </div>
      </section>

      <section className="card own">
        <div className="card-head">
          <h2 className="card-title">Own items, talents, glyphs and ESC</h2>
          {cls ? <div className="card-aside">
            <button type="button" className="linkbtn" disabled={!touched(cls.id)} onClick={() => without((k) => split(k)[0] === cls.id)}>Reset {cls.name}</button>
            {classes.length > 1 ? <> · <button type="button" className="linkbtn" title="Items the other class cannot wear are skipped; its talents stay as they are" onClick={copy}>Copy to the other classes</button></> : null}
          </div> : null}
        </div>
        {!cls ? <div className="empty">Choose a specialization first.</div> : <>
          <div className="class-tabs" role="tablist">
            {classes.map((h) => (
              <button type="button" role="tab" key={h.id} aria-selected={h.id === cls.id} className={"class-tab" + (h.id === cls.id ? " on" : "")} style={{ ["--cls" as any]: h.color }} onClick={() => setOpen(h.id)}>
                {h.name}{touched(h.id) ? <span className="muted small"> changed</span> : null}
              </button>
            ))}
          </div>
          {split2 ? <div className="class-tabs spec-tabs" role="tablist" style={{ ["--cls" as any]: cls.color }}>
            {mine.length > 1 ? <button type="button" role="tab" aria-selected={!pick} className={"class-tab" + (pick ? "" : " on")} onClick={() => setSpec("")}>All specializations</button> : null}
            {mine.map((p) => (
              <button type="button" role="tab" key={p} aria-selected={p === pick} className={"class-tab" + (p === pick ? " on" : "")} onClick={() => setSpec(p)}>
                {specName(p)}{draft.own[p] ? <span className="muted small"> own list</span> : null}
              </button>
            ))}
          </div> : null}
          <div className="muted small">
            {pick && draft.own[pick] ? <>Everything below is only for {specName(pick)} {cls.name}. <button type="button" className="linkbtn" onClick={() => without((k) => k === pick)}>Use the list of the class</button></>
              : pick ? <>{specName(pick)} uses the list of the class. Change anything below and it gets its own.</>
              : <>Everything below is only for {cls.name}{follow.length < mine.length ? follow.length ? `: ${follow.map(specName).join(", ")}` : ". Every chosen specialization has its own list, so this one is not used" : ""}.{mine.length > 1 ? " Choose a specialization above to give it its own list." : ""}</>}
          </div>
        </>}
      </section>
      {view && cls ? <>
        <Items key={"i" + (pick || cls.id)} cat={cat} draft={view} set={setOwn} preview={preview} title={label} />
        <Choice cat={cat} draft={view} set={setOwn} title={label} />
        <Esc cat={cat} draft={view} set={setOwn} title={label} />
      </> : null}

      <details className="card fold">
        <summary className="card-head"><h2 className="card-title">More settings</h2></summary>
        <div className="fields">
          <NumberField label="Places in the report" value={draft.shown} min={1} max={20} onChange={(shown) => set({ shown })} hint="How many builds to show in each list" />
          <NumberField label="Processes" value={draft.workers} min={1} max={8} onChange={(workers) => set({ workers })} hint="1 is the fastest: several only make the graphics card switch between them" />
          <NumberField label="Time limit, minutes" value={draft.budget} min={0} max={10080} step={30} onChange={(budget) => set({ budget })} hint="Then the run pauses. 0 means no limit" />
          <label className="field wide">
            <span className="field-l">Label</span>
            <input value={draft.title} maxLength={80} placeholder="For example, no legendaries" onChange={(e) => set({ title: e.target.value })} />
          </label>
        </div>
      </details>

      {draft.workers > 1 ? <section className="card warn">
        <b>{draft.workers} processes make a run much slower.</b> They wait for each other at the graphics card, and each one starts from an empty list of the best builds.{" "}
        <button type="button" className="linkbtn" onClick={() => set({ workers: 1 })}>Use 1 process</button>
      </section> : null}

      <TimeCard plan={plan} speed={speed} count={picks.length} busy={busy} name={name} measure={measure} stop={() => { post("/api/measure/stop").catch(() => {}); }} />

      <div className="launch">
        <div className="launch-text">
          {wrong ? <span className="bad" role="alert">{wrong}</span> : !picks.length ? "Choose a specialization." : (
            <>
              <b>{picks.length === 1 ? name(picks[0]) : plural(picks.length, "run")}</b>
              {plan?.seconds != null && !plan.missing ? <b> · ≈ {about(plan.seconds)}</b> : null}
              {preview ? <span className="muted"> · {picks.length > 1 ? `${name(lead)}: ` : ""}{plural(preview.items.length, "item")}, {plural(preview.total, "item set")}</span> : counting ? <span className="muted"> · counting the size…</span> : null}
            </>
          )}
        </div>
        <button type="button" className="btn" onClick={() => setDraft(emptyDraft())}>Reset</button>
        <button type="button" className="btn primary" disabled={!picks.length || sending || !!wrong} onClick={start}>{sending ? "Starting…" : picks.length > 1 ? "Add to queue" : "Start"}</button>
      </div>
    </div>
  );
}
