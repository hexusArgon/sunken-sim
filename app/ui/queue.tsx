import { useEffect, useState } from "react";
import { Wc3Name } from "./shared/sims-ui";
import { Catalog, Job, POOL_NAME, Settings, Summary, about, big, day, foes, get, num, plural, points, post, span, thing, title, until } from "./lib";

export const STATUS: Record<Job["status"], string> = { queued: "Queued", running: "Running", report: "Building report", paused: "Paused", failed: "Failed", done: "Done" };
export type Act = (id: string, what: string, body?: unknown) => Promise<void>;
export const share = (job: Job) => (job.total ? Math.min(1, (job.done ?? 0) / job.total) : 0);
export const stopping = (job: Job) => job.status === "running" && job.note !== "";
export const CANCEL = "Cancel this run? Everything it has counted is deleted and cannot be restored.";

const about_run = (s: Settings) => {
  const own = [s.add.length && `${s.add.length} added`, s.force.length && `${s.force.length} always worn`, s.ban.length && `${s.ban.length} banned`,
    s.on.length + s.off.length && "own talents and glyphs", (s.esc.length || s.esc_points !== null) && `${points(s)} ESC points`].filter(Boolean).join(", ");
  return `${s.title ? s.title + " · " : ""}top ${s.top} · ${POOL_NAME[s.pool]} · ${foes(s)}${s.polish ? "" : " · no polishing"}${own ? " · " + own : ""}`;
};

function Name({ cat, s }: { cat: Catalog; s: Settings }) {
  const { hero, spec } = title(cat, s);
  return <><span style={{ color: cat.palette.spec }}>{spec}</span> <span style={{ color: hero.color }}>{hero.name}</span></>;
}

function Log({ id }: { id: string }) {
  const [text, setText] = useState<string | null>(null);
  useEffect(() => { get<{ log: string }>(`/api/queue/${id}/log`).then((r) => setText(r.log || "The log is empty."), (e) => setText(e.message)); }, [id]);
  return <pre className="log">{text ?? "Loading the log…"}</pre>;
}

// The run's four stages.
function Stages({ job }: { job: Job }) {
  const names = ["Check", "Scan", ...(job.settings.polish ? ["Polishing"] : []), "Report"];
  const at = job.status === "report" ? names.length - 1 : job.polishing ? 2 : job.total ? 1 : 0;
  return <ol className="stages">{names.map((n, i) => <li key={n} className={i < at ? "past" : i === at ? "now" : ""} aria-current={i === at ? "step" : undefined}>{n}</li>)}</ol>;
}

// What is still to be simmed. A click marks a thing, the button switches the marked ones off for the rest of the run.
function Left({ cat, job, busy, act }: { cat: Catalog; job: Job; busy: boolean; act: Act }) {
  const s = job.settings, scan = job.scan!;
  const [tab, setTab] = useState<"items" | "talents" | "glyphs" | "gone">("items");
  const [marked, setMarked] = useState<string[]>([]);
  const [all, setAll] = useState(false);
  const live = new Set([...scan.left, ...(job.polishing ? scan.finished : []), ...scan.talents, ...scan.glyphs]);
  const picked = marked.filter((c) => live.has(c) && !s.gone.includes(c));
  const can = (job.status === "running" && !stopping(job)) || job.status === "paused" || job.status === "failed";
  const flip = (c: string) => setMarked(picked.includes(c) ? picked.filter((x) => x !== c) : [...picked, c]);
  const chip = (code: string, done = false) => {
    const t = thing(cat, code, s.hero), on = picked.includes(code), fixed = scan.forced.includes(code);
    return (
      <button type="button" key={code} className={"thing" + (on ? " marked" : "") + (done ? " done" : "")} aria-pressed={on} disabled={!can || done || fixed}
        title={done ? "Finished: it does not come up again in the scan" : fixed ? "Always worn in this run" : on ? "Marked to switch off" : undefined} onClick={() => flip(code)}>
        <Wc3Name name={t.name} tip={t.tip} color={t.color} />
      </button>
    );
  };
  const tabs: Array<[typeof tab, string, number]> = [["items", "Items", job.polishing ? scan.finished.length : scan.left.length], ["talents", "Talents", scan.talents.length], ["glyphs", "Glyphs", scan.glyphs.length]];
  if (s.gone.length) tabs.push(["gone", "Switched off", s.gone.length]);
  const items = job.polishing ? scan.finished : scan.left, shown = all ? items : items.slice(0, 48);
  return (
    <div className="left">
      <div className="left-head">
        <b>{job.polishing ? "In the polishing" : "Left to sim"}</b>
        <div className="seg" role="tablist">
          {tabs.map(([id, t, n]) => <button type="button" role="tab" key={id} aria-selected={tab === id} className={"seg-btn" + (tab === id ? " on" : "")} onClick={() => setTab(id)}>{t} <span className="mono muted">{n}</span></button>)}
        </div>
      </div>
      {tab === "items" ? <>
        <div className="muted small">
          {job.polishing ? "The scan is over. The best builds try swaps over these and all other items of the class." : <>
            Items finish one by one: once every set with an item is counted, the scan never uses it again.
            {scan.left[0] ? <> Now finishing <Wc3Name {...thing(cat, scan.left[0], s.hero)} />, {Math.floor(scan.share * 100)}%.</> : null}
          </>}
        </div>
        <div className="things">{shown.map((c) => chip(c))}{items.length > shown.length ? <button type="button" className="linkbtn" onClick={() => setAll(true)}>{items.length - shown.length} more</button> : null}</div>
        {!job.polishing && scan.finished.length ? <details className="fold small"><summary>Finished: {scan.finished.length} of {scan.finished.length + scan.left.length}</summary><div className="things">{scan.finished.map((c) => chip(c, true))}</div></details> : null}
      </> : tab === "gone" ? <div className="things">{s.gone.map((c) => { const t = thing(cat, c, s.hero); return <span className="thing off" key={c}><Wc3Name name={t.name} tip={t.tip} color={t.color} /></span>; })}</div> : <>
        <div className="muted small">Every strong item set tries all of them, so they stay in use until the end of the run.</div>
        <div className="things">{(tab === "talents" ? scan.talents : scan.glyphs).map((c) => chip(c))}</div>
      </>}
      {picked.length ? (
        <div className="left-act">
          <button type="button" className="btn danger" disabled={busy} onClick={() => act(job.id, "off", picked).then(() => setMarked([]))}>Switch off {picked.length === 1 ? thing(cat, picked[0], s.hero).name : plural(picked.length, "thing")}</button>
          <button type="button" className="btn" onClick={() => setMarked([])}>Keep</button>
          <span className="muted small">{job.status === "running" ? "The run restarts itself with its progress kept, which takes about a minute. " : ""}Switching back on in this run is not possible.</span>
        </div>
      ) : can && tab !== "gone" ? <div className="muted small">Click a name to switch it off for the rest of the run.</div> : null}
    </div>
  );
}

function RunCard({ cat, job, busy, act, onAgain }: { cat: Catalog; job: Job; busy: boolean; act: Act; onAgain: (s: Settings) => void }) {
  const [log, setLog] = useState(false);
  const s = job.settings, part = share(job), halt = stopping(job), live = job.status === "running" || job.status === "report";
  return (
    <article className={"card job " + job.status} style={{ ["--cls" as any]: title(cat, s).hero.color }}>
      <div className="job-head">
        <div><div className="job-title"><Name cat={cat} s={s} /></div><div className="muted small">{about_run(s)}</div></div>
        <span className={"badge " + job.status}>{halt ? (job.cancel ? "Cancelling" : job.relaunch ? "Switching off" : "Pausing") : STATUS[job.status]}</span>
      </div>
      {live ? <Stages job={job} /> : null}
      {job.total && job.status !== "report" ? (
        <>
          <div className="run-top">
            <div className="run-pct mono">{job.polishing ? "100" : (part * 100).toFixed(part < 0.1 ? 2 : 1)}<small>%</small></div>
            <div className="run-bar">
              <div className="progress" role="progressbar" aria-label="Scan" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(part * 100)}><span style={{ width: `${part * 100}%` }} /></div>
              <div className="muted small">{num(job.done ?? 0)} of {num(job.total)} item sets</div>
            </div>
          </div>
          <dl className="facts">
            <div><dt>Best DPS</dt><dd className="good">{job.best || "—"}</dd></div>
            <div><dt>Elapsed</dt><dd>{span(job.seconds)}</dd></div>
            <div><dt>Left</dt><dd>{job.eta?.left != null ? `≈ ${about(job.eta.left)}${job.eta.scan_only ? " of the scan, then polishing" : ""}` : job.status === "running" ? (job.polishing ? "not known yet" : "known in half a minute") : "—"}</dd></div>
            <div><dt>Done by</dt><dd>{job.status === "running" && job.eta?.left != null && !job.eta.scan_only ? until(job.eta.left) : "—"}</dd></div>
          </dl>
          {job.polishing ? <div className="muted small mono">{job.line}</div> : null}
        </>
      ) : null}
      {job.status === "running" && !job.total ? <div className="muted small">Preparing the kernel and checking the graphics card's accuracy…</div> : null}
      {job.note ? <div className={"small" + (job.status === "failed" ? " bad" : " muted")}>{job.note}</div> : null}
      <div className="job-act">
        {job.status === "running" ? <button type="button" className="btn primary" disabled={busy || halt} onClick={() => act(job.id, "pause")}>Pause</button> : null}
        {job.status === "paused" || job.status === "failed" ? <button type="button" className="btn primary" disabled={busy} onClick={() => act(job.id, "resume")}>Resume</button> : null}
        <button type="button" className="btn danger" disabled={busy || job.cancel} onClick={() => { if (window.confirm(CANCEL)) act(job.id, "cancel"); }}>Cancel run</button>
        <span className="grow" />
        <button type="button" className="btn" onClick={() => onAgain(s)}>Reuse settings</button>
        <button type="button" className="btn" aria-expanded={log} onClick={() => setLog(!log)}>{log ? "Hide log" : "Log"}</button>
      </div>
      {job.scan && job.status !== "report" ? <Left cat={cat} job={job} busy={busy} act={act} /> : null}
      {log ? <Log id={job.id} /> : null}
    </article>
  );
}

export function QueueView({ cat, jobs, runs, refresh, onAgain }: { cat: Catalog; jobs: Job[]; runs: Summary[]; refresh: () => Promise<void>; onAgain: (s: Settings) => void }) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const act: Act = async (id, what, body) => {
    setBusy(true);
    setError("");
    try { await post(`/api/queue/${id}/${what}`, body ?? null); await refresh(); } catch (e) { setError((e as Error).message); }
    setBusy(false);
  };
  const now = jobs.filter((j) => j.status === "running" || j.status === "report");
  const next = jobs.filter((j) => j.status === "queued").sort((a, b) => a.order - b.order);
  const held = jobs.filter((j) => j.status === "paused" || j.status === "failed");
  const done = jobs.filter((j) => j.status === "done").sort((a, b) => (b.finished ?? 0) - (a.finished ?? 0));
  // when each waiting run starts: the sum of what is before it, while every time is known
  let wait: number | null = now.every((j) => j.eta?.left != null) ? now.reduce((a, j) => a + j.eta!.left!, 0) : null;
  const starts = next.map((j) => { const at = wait; wait = wait != null && j.eta?.left != null ? wait + j.eta.left : null; return at; });
  return (
    <>
      <div className="home-head"><h1 className="h1">Runs</h1><a className="btn primary" href="#/new">New run</a></div>
      {error ? <div className="bad" role="alert">{error}</div> : null}
      <div className="jobs">
        {now.map((j) => <RunCard key={j.id} cat={cat} job={j} busy={busy} act={act} onAgain={onAgain} />)}
        {!now.length ? <div className="empty">{next.length ? "The next run starts in a moment." : "Nothing is running."}</div> : null}
      </div>
      <section className="sec">
        <div className="home-head"><h2 className="h2">Queue <span className="muted">{next.length || ""}</span></h2>{next.length && wait != null ? <span className="muted small">Everything is done in ≈ {about(wait)}, by {until(wait)}</span> : null}</div>
        {next.length ? (
          <ol className="queue">
            {next.map((j, i) => (
              <li key={j.id}>
                <span className="queue-n mono">{i + 1}</span>
                <span className="queue-body"><b><Name cat={cat} s={j.settings} /></b><span className="muted small">{about_run(j.settings)}</span></span>
                <span className="queue-time small">{j.eta?.left != null ? <>≈ {about(j.eta.left)}</> : "time unknown"}<span className="muted">{starts[i] != null && (now.length || i) ? `starts ${until(starts[i]!)}` : ""}</span></span>
                <span className="queue-act">
                  <button type="button" className="btn icon" aria-label="Move up" disabled={busy || !i} onClick={() => act(j.id, "up")}>↑</button>
                  <button type="button" className="btn icon" aria-label="Move down" disabled={busy || i === next.length - 1} onClick={() => act(j.id, "down")}>↓</button>
                  <button type="button" className="btn" disabled={busy} onClick={() => act(j.id, "pause")}>Hold</button>
                  <button type="button" className="btn danger" disabled={busy} onClick={() => { if (window.confirm("Remove this run from the queue?")) act(j.id, "cancel"); }}>Remove</button>
                </span>
              </li>
            ))}
          </ol>
        ) : <div className="muted small">Runs go one at a time. New ones wait here; you can close the window, the queue goes on by itself.</div>}
      </section>
      {held.length ? <section className="sec"><h2 className="h2">Paused</h2><div className="jobs">{held.map((j) => <RunCard key={j.id} cat={cat} job={j} busy={busy} act={act} onAgain={onAgain} />)}</div></section> : null}
      {done.length ? (
        <section className="sec">
          <h2 className="h2">Finished</h2>
          <div className="table-wrap">
            <table className="tbl">
              <thead><tr><th>Specialization</th><th>Settings</th><th className="num">Best DPS</th><th className="num">Fights</th><th className="num">Forecast</th><th className="num">Run time</th><th>Finished</th></tr></thead>
              <tbody>
                {done.map((j) => {
                  const s = j.settings, r = runs.find((x) => x.id === j.id);
                  const best = r ? Math.max(...Object.values(r.pools).map((p) => p.dps)) : null;
                  return (
                    <tr key={j.id}>
                      <td><a href={`#/class/${s.hero}/${s.spec}/${j.id}`}><Name cat={cat} s={s} /></a></td>
                      <td className="muted">{about_run(s)}</td>
                      <td className="num mono good">{best ? num(best) : "—"}</td><td className="num">{j.forecast ? big(j.forecast.fights) : "—"}</td><td className="num muted">{j.forecast ? about(j.forecast.seconds) : "—"}</td><td className="num">{span(j.seconds)}</td><td>{j.finished ? day(j.finished) : ""}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      ) : null}
    </>
  );
}
