import { useEffect, useMemo, useState } from "react";
import { ClassPage, type Data, type PageConfig, type TipTable } from "../../docs/sim-html/sources/sims-ui";
import { Catalog, POOL_NAME, Settings, Summary, conditions, day, foes, get, plural, post } from "./lib";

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
  if (s.add.length) out.push("добавлены: " + s.add.map(name).join(", "));
  if (s.force.length) out.push("закреплены: " + s.force.map(name).join(", "));
  if (s.ban.length) out.push("запрещены: " + s.ban.map(name).join(", "));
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

  if (!hero) return <div className="empty">Нет такого класса. <a href="#/">На главную</a></div>;
  if (!run || !tables) return (
    <div className="empty">
      У класса <b style={{ color: hero.color }}>{hero.name}</b> ещё нет готовых прогонов. <a href={`#/new/${hero.id}`}>Запустить прогон</a>
    </div>
  );
  if (error) return <div className="empty bad">Отчёт не открылся: {error}</div>;
  if (!data || data.id !== run.id) return <div className="empty">Загружаю отчёт…</div>;

  const s = run.settings;
  const remove = async () => {
    if (!window.confirm(run.old ? "Убрать этот старый прогон из приложения?" : "Удалить этот прогон с диска? Вернуть его нельзя.")) return;
    try { await post(`/api/runs/${run.id}/remove`); window.location.hash = `#/class/${hero.id}/${spec.id}`; reload(); } catch (e) { setError((e as Error).message); }
  };
  const extra = describe(cat, s);
  const cfg: PageConfig = {
    hero: hero.id, color: hero.color,
    // the other specializations are tabs only: a click opens their last run
    specs: specs.map((x) => ({ id: x.id, title: `${x.name} ${hero.name}`, pill: x.name, data: data.data })),
    talents: tables.talents, glyphs: tables.glyphs, itemTips: tables.items, nameTips: nameTips(cat, hero.id, data.data),
    start: { spec: spec.id, pool, place: Number(place) || undefined },
    eyebrow: `Sunken City v2.5.2c · уровень ${data.data.level} · ${foes(s)} · 30 секунд · ожидаемый урон`,
    meta: (
      <>
        {s.title ? <b>{s.title} · </b> : null}
        Перебор топ-{s.top} ({POOL_NAME[s.pool]}): {plural(run.done, "шестёрка", "шестёрки", "шестёрок")}{s.polish ? " и доводка по всем предметам" : ""} · {run.old ? "ноябрь, до исправлений модели" : day(run.finished)}
        {extra.map((t) => <div key={t}>{t[0].toUpperCase() + t.slice(1)}</div>)}
      </>
    ),
    tools: (
      <div className="run-tools">
        {list.length > 1 ? (
          <label className="inline">Прогон{" "}
            <select value={run.id} onChange={(e) => { window.location.hash = `#/class/${hero.id}/${spec.id}/${e.target.value}`; }}>
              {list.map((r) => <option key={r.id} value={r.id}>{r.old ? "ноябрь" : day(r.finished)} · топ {r.settings.top} · {foes(r.settings)}{r.settings.title ? ` · ${r.settings.title}` : ""}</option>)}
            </select>
          </label>
        ) : null}
        <button type="button" className="btn" onClick={() => onAgain(s)}>Повторить с настройками</button>
        <button type="button" className="btn danger" onClick={remove}>{run.old ? "Убрать" : "Удалить"}</button>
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
