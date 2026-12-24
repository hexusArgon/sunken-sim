import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { Wc3Name } from "./shared/sims-ui";
import { Catalog, DEFAULTS, POOL_NAME, Plan, Preview, Settings, Speed, about, get, plural, post } from "./lib";

import { TimeCard } from "./time";

type Common = Omit<Settings, "hero" | "spec">;
export type Draft = Common & { picks: string[] }; // picks: "hero/spec"
export const emptyDraft = (): Draft => ({ ...DEFAULTS, picks: [] });
export const draftOf = (s: Settings): Draft => {
  const { hero, spec, ...rest } = s;
  return { ...DEFAULTS, ...rest, picks: [`${hero}/${spec}`] };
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
        <button type="button" aria-label={`${label}: меньше`} onClick={() => put(value - step)} disabled={value <= min}>−</button>
        <input inputMode="numeric" value={text} onChange={(e) => { setText(e.target.value); const v = Number(e.target.value); if (e.target.value.trim() && Number.isInteger(v) && v >= min && v <= max) onChange(v); }}
          onBlur={() => setText(String(value))} />
        <button type="button" aria-label={`${label}: больше`} onClick={() => put(value + step)} disabled={value >= max}>+</button>
      </span>
      <span className="field-h">{bad ? `От ${min} до ${max}` : hint}</span>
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
type Row = { code: string; name: string; tip: string; type: "item" | "talent" | "glyph"; source?: string; kind?: string; own: string };

// Items, talents and glyphs with their place in the run: added, always worn, left out.
function Picker({ cat, draft, set, preview }: { cat: Catalog; draft: Draft; set: (d: Partial<Draft>) => void; preview: Preview | null }) {
  const [text, setText] = useState("");
  const [type, setType] = useState<Row["type"]>("item");
  const [src, setSrc] = useState("all");
  const [out, setOut] = useState(false);
  const heroes = [...new Set(draft.picks.map((p) => p.split("/")[0]))];
  const rows = useMemo<Row[]>(() => {
    if (type === "glyph") return Object.entries(cat.glyphs).map(([code, g]) => ({ code, name: g.name, tip: g.tip, type, own: "" }));
    if (type === "talent")
      return heroes.flatMap((h) => Object.entries(cat.talents[h]).map(([code, t]) => ({ code, name: t.name, tip: t.tip, type, own: heroes.length > 1 ? cat.heroes.find((x) => x.id === h)!.name : "" })));
    // only what every chosen class can wear
    const sets = heroes.map((h) => new Set(cat.heroItems[h]));
    const codes = sets.length ? [...sets[0]].filter((c) => sets.every((s) => s.has(c))) : Object.keys(cat.items);
    return codes.map((code) => { const i = cat.items[code]; return { code, name: i.name, tip: i.tip, type, source: i.source, kind: i.kind, own: "" }; }).sort((a, b) => a.name.localeCompare(b.name));
  }, [cat, type, heroes.join()]);
  const pool = new Set(preview ? [...preview.items, ...preview.talents, ...preview.glyphs] : []);
  const needle = text.trim().toLowerCase();
  const found = rows.filter((r) => (!needle || r.name.toLowerCase().includes(needle) || r.code.toLowerCase() === needle || r.tip.toLowerCase().includes(needle))
    && (type !== "item" || src === "all" || r.source === src) && (!out || !pool.has(r.code)));
  found.sort((a, b) => Number(b.name.toLowerCase().includes(needle)) - Number(a.name.toLowerCase().includes(needle)));
  const lists = { add: draft.add, force: draft.force, ban: draft.ban };
  const toggle = (key: keyof typeof lists, code: string) => {
    const next = { add: draft.add.filter((c) => c !== code), force: draft.force.filter((c) => c !== code), ban: draft.ban.filter((c) => c !== code) };
    if (!lists[key].includes(code)) next[key] = [...next[key], code];
    set(next);
  };
  const info = (code: string) => {
    if (cat.items[code]) return cat.items[code];
    for (const h of Object.values(cat.talents)) if (h[code]) return h[code];
    return cat.glyphs[code] ?? { name: code, tip: "" };
  };
  const chips = (key: keyof typeof lists, title: string, empty: string) => (
    <div className="zone">
      <div className="zone-t">{title}</div>
      {lists[key].length ? (
        <div className="chips">
          {lists[key].map((c) => (
            <span className={"chip pick-" + key} key={c}>
              <Wc3Name name={info(c).name} tip={info(c).tip} />
              <button type="button" aria-label={`Убрать ${info(c).name}`} onClick={() => toggle(key, c)}>×</button>
            </span>
          ))}
        </div>
      ) : <div className="muted small">{empty}</div>}
    </div>
  );
  const shown = found.slice(0, 60);
  return (
    <section className="card">
      <div className="card-head">
        <h2 className="card-title">Свои предметы, таланты и глифы</h2>
        <div className="card-aside muted small">Сверх топ-{draft.top}: этот список действует только на новый прогон</div>
      </div>
      <div className="zones">
        {chips("add", "Добавить в перебор", "Предметы войдут в перебор, даже если они вне топа.")}
        {chips("force", "Всегда надеты", "Предметы будут в каждой сборке, до пяти.")}
        {chips("ban", "Не использовать", "Предметы, таланты и глифы, которых не должно быть.")}
      </div>
      <div className="picker-bar">
        <input type="search" value={text} placeholder="Название или текст описания" aria-label="Поиск" onChange={(e) => setText(e.target.value)} />
        <div className="seg">
          {([["item", "Предметы"], ["talent", "Таланты"], ["glyph", "Глифы"]] as Array<[Row["type"], string]>).map(([id, t]) => (
            <button type="button" key={id} aria-pressed={type === id} className={"seg-btn" + (type === id ? " on" : "")} onClick={() => setType(id)}>{t}</button>
          ))}
        </div>
        {type === "item" ? (
          <select value={src} onChange={(e) => setSrc(e.target.value)} aria-label="Откуда предмет">
            <option value="all">Все источники</option><option value="shop">Shop</option><option value="drop">Drop</option><option value="legendary">Legendary</option>
          </select>
        ) : null}
        {preview ? <label className="inline"><input type="checkbox" checked={out} onChange={(e) => setOut(e.target.checked)} /> только вне перебора</label> : null}
      </div>
      {type === "talent" && !heroes.length ? <div className="empty">Сначала выбери класс.</div> : (
        <div className="picker" role="list">
          {shown.map((r) => (
            <div className="picker-row" role="listitem" key={r.code + r.own}>
              <span className="picker-name"><Wc3Name name={r.name} tip={r.tip} />{r.own ? <span className="lv"> {r.own}</span> : null}</span>
              <span>{r.source ? <span className={"src src-" + r.source}>{SRC[r.source]}</span> : null}</span>
              <span className="muted small">{pool.has(r.code) ? "в переборе" : ""}</span>
              <span className="picker-act">
                {r.type === "item" ? <>
                  <button type="button" className={lists.add.includes(r.code) ? "on add" : ""} aria-pressed={lists.add.includes(r.code)} onClick={() => toggle("add", r.code)}>Добавить</button>
                  <button type="button" className={lists.force.includes(r.code) ? "on force" : ""} aria-pressed={lists.force.includes(r.code)} disabled={r.kind === "stack"}
                    title={r.kind === "stack" ? "Эту вещь можно надеть несколько раз, закрепить её нельзя" : undefined} onClick={() => toggle("force", r.code)}>Закрепить</button>
                </> : null}
                <button type="button" className={lists.ban.includes(r.code) ? "on ban" : ""} aria-pressed={lists.ban.includes(r.code)} onClick={() => toggle("ban", r.code)}>Запретить</button>
              </span>
            </div>
          ))}
          {!shown.length ? <div className="empty">Ничего не найдено.</div> : null}
          {found.length > shown.length ? <div className="muted small picker-more">Показаны {shown.length} из {found.length}. Уточни поиск.</div> : null}
        </div>
      )}
    </section>
  );
}

export function Form({ cat, draft, setDraft, onStarted, busy }: { cat: Catalog; draft: Draft; setDraft: (d: Draft) => void; onStarted: () => void; busy: boolean }) {
  const [plan, setPlan] = useState<Plan | null>(null);
  const [speed, setSpeed] = useState<Speed | null>(null);
  const [preview, setPreview] = useState<Preview | null>(null);
  const [counting, setCounting] = useState(false);
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);
  const set = (d: Partial<Draft>) => setDraft({ ...draft, ...d });
  const { picks, ...common } = draft;
  const jobs = picks.map((p) => { const [hero, spec] = p.split("/"); return { hero, spec, ...common }; });
  const toggle = (keys: string[]) => {
    const all = keys.every((k) => picks.includes(k));
    set({ picks: all ? picks.filter((p) => !keys.includes(p)) : [...new Set([...picks, ...keys])] });
  };
  // the size of the first chosen run, and whether its settings are accepted
  const key = JSON.stringify([picks[0], draft.top, draft.pool, draft.add, draft.force, draft.ban, draft.targets]);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    setError("");
    if (!jobs.length) { setPreview(null); return; }
    const stop = new AbortController();
    const timer = window.setTimeout(() => {
      setCounting(true);
      post<Preview>("/api/preview", jobs[0], stop.signal).then((p) => { setPreview(p); setCounting(false); },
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
  const planKey = JSON.stringify([picks, { ...common, title: "" }, preview?.total, speed?.known, speed?.runs, speed?.measuring]);
  useEffect(() => {
    if (!jobs.length) { setPlan(null); return; }
    if (!preview) return;
    const stop = new AbortController();
    post<Plan>("/api/forecast", jobs, stop.signal).then(setPlan, () => { if (!stop.signal.aborted) setPlan(null); });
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

  return (
    <div className="form" ref={box}>
      <h1 className="h1">Новый прогон</h1>
      <section className="card">
        <div className="card-head">
          <h2 className="card-title">Кого прогнать</h2>
          <div className="card-aside">
            <button type="button" className="linkbtn" onClick={() => set({ picks: picks.length === all.length ? [] : all })}>{picks.length === all.length ? "Снять все" : `Все ${all.length}`}</button>
            {picks.length && picks.length < all.length ? <> · <button type="button" className="linkbtn" onClick={() => set({ picks: [] })}>Очистить</button></> : null}
          </div>
        </div>
        <div className="classes">
          {cat.heroes.map((h) => (
            <div className="class-row" key={h.id} style={{ ["--cls" as any]: h.color }}>
              <button type="button" className="class-name" title="Все специализации класса" onClick={() => toggle(h.specs.map((s) => `${h.id}/${s.id}`))}>{h.name}</button>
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
        <div className="card-head"><h2 className="card-title">Бой</h2></div>
        <div className="fields">
          <NumberField label="Целей" value={draft.targets} min={1} max={8} onChange={(targets) => set({ targets })} hint="От 1 до 8" />
          <div className="field">
            <span className="field-l">Кто цели</span>
            <span className="seg">
              <button type="button" aria-pressed={!draft.boss} className={"seg-btn" + (draft.boss ? "" : " on")} onClick={() => set({ boss: false })}>Обычные мобы</button>
              <button type="button" aria-pressed={draft.boss} className={"seg-btn" + (draft.boss ? " on" : "")} onClick={() => set({ boss: true })}>Боссы</button>
            </span>
            <span className="field-h">{draft.boss ? "Предметы дают свои бонусы против боссов" : "Бонусы предметов против боссов не считаются"}</span>
          </div>
          <Switch label="Герой в движении" on={draft.moving} onChange={(moving) => set({ moving })} hint="Работают бонусы предметов за движение" />
        </div>
        <div className="muted small">Бой длится 30 секунд, герой 15 уровня с 30 очками ESC. Эти числа заложены в расчёт и не меняются.</div>
      </section>

      <section className="card">
        <div className="card-head"><h2 className="card-title">Перебор</h2></div>
        <div className="fields">
          <NumberField label="Предметов в переборе" value={draft.top} min={10} max={250} step={10} onChange={(top) => set({ top })} hint="Лучшие по урону в одном слоте" />
          <div className="field">
            <span className="field-l">Откуда предметы</span>
            <span className="seg">
              {Object.entries(POOL_NAME).map(([id, t]) => <button type="button" key={id} aria-pressed={draft.pool === id} className={"seg-btn" + (draft.pool === id ? " on" : "")} onClick={() => set({ pool: id })}>{t}</button>)}
            </span>
            <span className="field-h">Легендарка входит в любой вариант</span>
          </div>
          <Switch label="Доводка" on={draft.polish} onChange={(polish) => set({ polish })} hint="После перебора лучшие сборки пробуют замены по всем предметам и талантам класса" />
        </div>
      </section>

      <Picker cat={cat} draft={draft} set={set} preview={preview} />

      <details className="card fold">
        <summary className="card-head"><h2 className="card-title">Дополнительно</h2></summary>
        <div className="fields">
          <NumberField label="Мест в отчёте" value={draft.shown} min={1} max={20} onChange={(shown) => set({ shown })} hint="Сколько сборок показать в каждом списке" />
          <NumberField label="Процессов" value={draft.workers} min={1} max={8} onChange={(workers) => set({ workers })} hint="Сколько процессов загружают видеокарту" />
          <NumberField label="Лимит времени, минут" value={draft.budget} min={0} max={10080} step={30} onChange={(budget) => set({ budget })} hint="Потом прогон встанет на паузу. 0 — без лимита" />
          <label className="field wide">
            <span className="field-l">Подпись</span>
            <input value={draft.title} maxLength={80} placeholder="Например, без легендарок" onChange={(e) => set({ title: e.target.value })} />
          </label>
        </div>
      </details>

      <TimeCard plan={plan} speed={speed} count={picks.length} busy={busy} name={name} measure={measure} stop={() => { post("/api/measure/stop").catch(() => {}); }} />

      <div className="launch">
        <div className="launch-text">
          {error ? <span className="bad" role="alert">{error}</span> : !picks.length ? "Выбери специализацию." : (
            <>
              <b>{picks.length === 1 ? name(picks[0]) : plural(picks.length, "прогон", "прогона", "прогонов")}</b>
              {plan?.seconds != null && !plan.missing ? <b> · ≈ {about(plan.seconds)}</b> : null}
              {preview ? <span className="muted"> · {picks.length > 1 ? `${name(picks[0])}: ` : ""}{plural(preview.items.length, "предмет", "предмета", "предметов")}, {plural(preview.total, "шестёрка", "шестёрки", "шестёрок")}</span> : counting ? <span className="muted"> · считаю размер…</span> : null}
            </>
          )}
        </div>
        <button type="button" className="btn" onClick={() => setDraft(emptyDraft())}>Сбросить</button>
        <button type="button" className="btn primary" disabled={!picks.length || sending || !!error} onClick={start}>{sending ? "Ставлю…" : picks.length > 1 ? "Поставить в очередь" : "Запустить"}</button>
      </div>
    </div>
  );
}
