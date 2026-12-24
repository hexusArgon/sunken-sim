import { useEffect, useState } from "react";
import { Catalog, Job, POOL_NAME, Settings, Summary, about, big, day, foes, get, num, plural, post, span, until } from "./lib";

const STATUS: Record<Job["status"], string> = { queued: "В очереди", running: "Идёт", report: "Собирает отчёт", paused: "На паузе", failed: "Ошибка", done: "Готов" };

function Log({ id }: { id: string }) {
  const [text, setText] = useState<string | null>(null);
  useEffect(() => { get<{ log: string }>(`/api/queue/${id}/log`).then((r) => setText(r.log || "Журнал пуст."), (e) => setText(e.message)); }, [id]);
  return <pre className="log">{text ?? "Загружаю журнал…"}</pre>;
}

function JobCard({ cat, job, busy, act, onAgain }: { cat: Catalog; job: Job; busy: boolean; act: (id: string, what: string) => void; onAgain: (s: Settings) => void }) {
  const [log, setLog] = useState(false);
  const s = job.settings, hero = cat.heroes.find((h) => h.id === s.hero)!;
  const spec = hero.specs.find((x) => x.id === s.spec)?.name ?? s.spec;
  const part = job.total ? Math.min(1, (job.done ?? 0) / job.total) : 0;
  const own = [s.add.length && `добавлено ${s.add.length}`, s.force.length && `закреплено ${s.force.length}`, s.ban.length && `запрещено ${s.ban.length}`].filter(Boolean).join(", ");
  const stopping = job.status === "running" && job.note !== "";
  return (
    <article className={"card job " + job.status}>
      <div className="job-head">
        <div>
          <div className="job-title" style={{ color: hero.color }}>{spec} {hero.name}</div>
          <div className="muted small">{s.title ? s.title + " · " : ""}топ {s.top} · {POOL_NAME[s.pool]} · {foes(s)}{s.polish ? "" : " · без доводки"}{own ? " · " + own : ""}</div>
        </div>
        <span className={"badge " + job.status}>{STATUS[job.status]}</span>
      </div>
      {(job.status === "running" || job.status === "paused") && job.total ? (
        <>
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(part * 100)}><span style={{ width: `${part * 100}%` }} /></div>
          <div className="muted small job-line">
            <span>{job.polishing ? "Перебор готов, идёт доводка" : `${(part * 100).toFixed(1)}% · ${num(job.done ?? 0)} из ${num(job.total)} шестёрок`}</span>
            {job.best ? <span>лучший DPS {job.best}</span> : null}
            <span>прошло {span(job.seconds)}</span>
            {job.status !== "running" ? (job.eta?.left != null ? <span>осталось ≈ {about(job.eta.left)}</span> : null) : job.eta?.left != null ? <span>осталось ≈ {about(job.eta.left)}, до {until(job.eta.left)}</span> : <span>время станет ясно через полминуты</span>}
          </div>
          {job.polishing ? <div className="muted small mono">{job.line}</div> : null}
        </>
      ) : null}
      {job.status === "queued" && job.eta?.left != null ? <div className="muted small">Займёт ≈ {about(job.eta.left)}{job.eta.source === "rough" ? ", оценка грубая" : ""}</div> : null}
      {job.status === "running" && !job.total ? <div className="muted small">Готовит ядро и проверяет точность видеокарты…</div> : null}
      {job.note ? <div className={"small" + (job.status === "failed" ? " bad" : " muted")}>{job.note}</div> : null}
      <div className="job-act">
        {job.status === "running" ? <button type="button" className="btn" disabled={busy || stopping} onClick={() => act(job.id, "pause")}>{stopping ? "Останавливается…" : "Пауза"}</button> : null}
        {job.status === "queued" ? <><button type="button" className="btn" disabled={busy} onClick={() => act(job.id, "first")}>Следующим</button><button type="button" className="btn" disabled={busy} onClick={() => act(job.id, "pause")}>Отложить</button></> : null}
        {job.status === "paused" || job.status === "failed" ? <button type="button" className="btn primary" disabled={busy} onClick={() => act(job.id, "resume")}>Продолжить</button> : null}
        <button type="button" className="btn" onClick={() => onAgain(s)}>Повторить с настройками</button>
        <button type="button" className="btn" aria-expanded={log} onClick={() => setLog(!log)}>{log ? "Скрыть журнал" : "Журнал"}</button>
        {job.status !== "running" && job.status !== "report" ? <button type="button" className="btn danger" disabled={busy} onClick={() => act(job.id, "remove")}>Удалить</button> : null}
      </div>
      {log ? <Log id={job.id} /> : null}
    </article>
  );
}

export function QueueView({ cat, jobs, runs, refresh, onAgain }: { cat: Catalog; jobs: Job[]; runs: Summary[]; refresh: () => Promise<void>; onAgain: (s: Settings) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const act = async (id: string, what: string) => {
    if (what === "remove" && !window.confirm("Удалить этот прогон с диска вместе с сохранённым местом? Вернуть его нельзя.")) return;
    setBusy(true);
    setError("");
    try { await post(`/api/queue/${id}/${what}`); await refresh(); } catch (e) { setError((e as Error).message); }
    setBusy(false);
  };
  const rank = { running: 0, report: 0, queued: 1, failed: 2, paused: 3, done: 4 };
  const open = jobs.filter((j) => j.status !== "done").sort((a, b) => rank[a.status] - rank[b.status]);
  const active = open.filter((j) => j.status !== "paused" && j.status !== "failed");
  const total = active.length && active.every((j) => j.eta?.left != null) ? active.reduce((a, j) => a + j.eta!.left!, 0) : null;
  const done = jobs.filter((j) => j.status === "done").sort((a, b) => (b.finished ?? 0) - (a.finished ?? 0));
  return (
    <>
      <div className="home-head"><h1 className="h1">Прогоны</h1><a className="btn primary" href="#/new">Новый прогон</a></div>
      <div className="note">Прогоны идут по одному. Окно можно закрыть: очередь досчитается сама, и готовое появится на главной.</div>
      {error ? <div className="bad" role="alert">{error}</div> : null}
      {total != null && active.length > 1 ? <div className="queue-sum"><b>Вся очередь ≈ {about(total)}</b><span className="muted"> · {plural(active.length, "прогон", "прогона", "прогонов")}, закончится {until(total)}</span></div> : null}
      <div className="jobs">
        {open.map((j) => <JobCard key={j.id} cat={cat} job={j} busy={busy} act={act} onAgain={onAgain} />)}
        {!open.length ? <div className="empty">Очередь пуста.</div> : null}
      </div>
      {done.length ? (
        <div className="sec">
          <h2 className="h2">Готовые</h2>
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th>Специализация</th><th>Настройки</th><th className="num">Лучший DPS</th><th className="num">Боёв</th><th className="num">Прогноз</th><th className="num">Время прогона</th><th>Закончен</th></tr></thead>
              <tbody>
                {done.map((j) => {
                  const s = j.settings, hero = cat.heroes.find((h) => h.id === s.hero)!, r = runs.find((x) => x.id === j.id);
                  const best = r ? Math.max(...Object.values(r.pools).map((p) => p.dps)) : null;
                  return (
                    <tr key={j.id}>
                      <td><a style={{ color: hero.color }} href={`#/class/${s.hero}/${s.spec}/${j.id}`}>{hero.specs.find((x) => x.id === s.spec)?.name} {hero.name}</a></td>
                      <td className="muted">{s.title ? s.title + " · " : ""}топ {s.top} · {POOL_NAME[s.pool]} · {foes(s)}</td>
                      <td className="num mono">{best ? num(best) : "—"}</td><td className="num">{j.forecast ? big(j.forecast.fights) : "—"}</td><td className="num muted">{j.forecast ? about(j.forecast.seconds) : "—"}</td><td className="num">{span(j.seconds)}</td><td>{j.finished ? day(j.finished) : ""}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      ) : null}
    </>
  );
}
