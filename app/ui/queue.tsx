import { useEffect, useState } from "react";
import { Catalog, Job, POOL_NAME, Settings, Summary, about, big, day, foes, get, num, plural, post, span, until } from "./lib";

const STATUS: Record<Job["status"], string> = { queued: "Queued", running: "Running", report: "Building report", paused: "Paused", failed: "Failed", done: "Done" };

function Log({ id }: { id: string }) {
  const [text, setText] = useState<string | null>(null);
  useEffect(() => { get<{ log: string }>(`/api/queue/${id}/log`).then((r) => setText(r.log || "The log is empty."), (e) => setText(e.message)); }, [id]);
  return <pre className="log">{text ?? "Loading the log…"}</pre>;
}

function JobCard({ cat, job, busy, act, onAgain }: { cat: Catalog; job: Job; busy: boolean; act: (id: string, what: string) => void; onAgain: (s: Settings) => void }) {
  const [log, setLog] = useState(false);
  const s = job.settings, hero = cat.heroes.find((h) => h.id === s.hero)!;
  const spec = hero.specs.find((x) => x.id === s.spec)?.name ?? s.spec;
  const part = job.total ? Math.min(1, (job.done ?? 0) / job.total) : 0;
  const own = [s.add.length && `${s.add.length} added`, s.force.length && `${s.force.length} always worn`, s.ban.length && `${s.ban.length} banned`, s.on.length + s.off.length && "own talents and glyphs"].filter(Boolean).join(", ");
  const stopping = job.status === "running" && job.note !== "";
  return (
    <article className={"card job " + job.status}>
      <div className="job-head">
        <div>
          <div className="job-title" style={{ color: hero.color }}>{spec} {hero.name}</div>
          <div className="muted small">{s.title ? s.title + " · " : ""}top {s.top} · {POOL_NAME[s.pool]} · {foes(s)}{s.polish ? "" : " · no polishing"}{own ? " · " + own : ""}</div>
        </div>
        <span className={"badge " + job.status}>{STATUS[job.status]}</span>
      </div>
      {(job.status === "running" || job.status === "paused") && job.total ? (
        <>
          <div className="progress" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(part * 100)}><span style={{ width: `${part * 100}%` }} /></div>
          <div className="muted small job-line">
            <span>{job.polishing ? "Scan done, polishing" : `${(part * 100).toFixed(1)}% · ${num(job.done ?? 0)} of ${num(job.total)} item sets`}</span>
            {job.best ? <span>best DPS {job.best}</span> : null}
            <span>elapsed {span(job.seconds)}</span>
            {job.status !== "running" ? (job.eta?.left != null ? <span>≈ {about(job.eta.left)} left</span> : null) : job.eta?.left != null ? <span>≈ {about(job.eta.left)} left, until {until(job.eta.left)}</span> : <span>time will be known in half a minute</span>}
          </div>
          {job.polishing ? <div className="muted small mono">{job.line}</div> : null}
        </>
      ) : null}
      {job.status === "queued" && job.eta?.left != null ? <div className="muted small">Will take ≈ {about(job.eta.left)}{job.eta.source === "rough" ? ", rough estimate" : ""}</div> : null}
      {job.status === "running" && !job.total ? <div className="muted small">Preparing the kernel and checking the graphics card's accuracy…</div> : null}
      {job.note ? <div className={"small" + (job.status === "failed" ? " bad" : " muted")}>{job.note}</div> : null}
      <div className="job-act">
        {job.status === "running" ? <button type="button" className="btn" disabled={busy || stopping} onClick={() => act(job.id, "pause")}>{stopping ? "Stopping…" : "Pause"}</button> : null}
        {job.status === "queued" ? <><button type="button" className="btn" disabled={busy} onClick={() => act(job.id, "first")}>Run next</button><button type="button" className="btn" disabled={busy} onClick={() => act(job.id, "pause")}>Pause</button></> : null}
        {job.status === "paused" || job.status === "failed" ? <button type="button" className="btn primary" disabled={busy} onClick={() => act(job.id, "resume")}>Resume</button> : null}
        <button type="button" className="btn" onClick={() => onAgain(s)}>Reuse settings</button>
        <button type="button" className="btn" aria-expanded={log} onClick={() => setLog(!log)}>{log ? "Hide log" : "Log"}</button>
        {job.status !== "running" && job.status !== "report" ? <button type="button" className="btn danger" disabled={busy} onClick={() => act(job.id, "remove")}>Delete</button> : null}
      </div>
      {log ? <Log id={job.id} /> : null}
    </article>
  );
}

export function QueueView({ cat, jobs, runs, refresh, onAgain }: { cat: Catalog; jobs: Job[]; runs: Summary[]; refresh: () => Promise<void>; onAgain: (s: Settings) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const act = async (id: string, what: string) => {
    if (what === "remove" && !window.confirm("Delete this run and its saved place from the disk? It cannot be restored.")) return;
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
      <div className="home-head"><h1 className="h1">Runs</h1><a className="btn primary" href="#/new">New run</a></div>
      <div className="note">Runs go one at a time. You can close the window: the queue finishes by itself, and the results appear on the main page.</div>
      {error ? <div className="bad" role="alert">{error}</div> : null}
      {total != null && active.length > 1 ? <div className="queue-sum"><b>Whole queue ≈ {about(total)}</b><span className="muted"> · {plural(active.length, "run")}, done by {until(total)}</span></div> : null}
      <div className="jobs">
        {open.map((j) => <JobCard key={j.id} cat={cat} job={j} busy={busy} act={act} onAgain={onAgain} />)}
        {!open.length ? <div className="empty">The queue is empty.</div> : null}
      </div>
      {done.length ? (
        <div className="sec">
          <h2 className="h2">Finished</h2>
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th>Specialization</th><th>Settings</th><th className="num">Best DPS</th><th className="num">Fights</th><th className="num">Forecast</th><th className="num">Run time</th><th>Finished</th></tr></thead>
              <tbody>
                {done.map((j) => {
                  const s = j.settings, hero = cat.heroes.find((h) => h.id === s.hero)!, r = runs.find((x) => x.id === j.id);
                  const best = r ? Math.max(...Object.values(r.pools).map((p) => p.dps)) : null;
                  return (
                    <tr key={j.id}>
                      <td><a style={{ color: hero.color }} href={`#/class/${s.hero}/${s.spec}/${j.id}`}>{hero.specs.find((x) => x.id === s.spec)?.name} {hero.name}</a></td>
                      <td className="muted">{s.title ? s.title + " · " : ""}top {s.top} · {POOL_NAME[s.pool]} · {foes(s)}</td>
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
