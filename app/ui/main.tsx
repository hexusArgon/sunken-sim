import { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { ClassView } from "./class";
import { Draft, Form, draftOf, emptyDraft, oldDraft } from "./form";
import { Home } from "./home";
import { Catalog, Job, Settings, Summary, about, get, post, title } from "./lib";
import { LoadLimits, useLimits } from "./limits";
import { QueueView, share, stopping } from "./queue";

const readRoute = () => window.location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent).filter(Boolean);

function loadDraft(): Draft {
  try {
    const now = localStorage.getItem("draft-3");
    const d: Draft = now ? { ...emptyDraft(), ...JSON.parse(now) } : oldDraft(JSON.parse(localStorage.getItem("draft-2") || "{}"));
    // the default was 150 items until the polishing stage learned to look outside the scan
    if (!localStorage.getItem("top-100")) { if (d.top === 150) d.top = 100; localStorage.setItem("top-100", "1"); }
    // measured 2026-12-26: one process with the processor's help is the best setting: the choice of talents 2-7 times faster, the scan 1.1-1.4
    if (!localStorage.getItem("one-and-cpu")) { d.workers = 1; d.cpu = true; localStorage.setItem("one-and-cpu", "1"); }
    return d;
  } catch { return emptyDraft(); }
}

// The run that goes now, on every page.
function Going({ cat, job, refresh, waiting }: { cat: Catalog; job: Job; refresh: () => Promise<void>; waiting: number }) {
  const { hero, spec } = title(cat, job.settings), part = job.status === "report" || job.polishing ? 1 : share(job);
  return (
    <div className="going">
      <a href="#/queue"><span style={{ color: cat.palette.spec }}>{spec}</span> <span style={{ color: hero.color }}>{hero.name}</span></a>
      <div className="progress"><span style={{ width: `${part * 100}%` }} /></div>
      <div className="small muted">{stopping(job) ? "Stopping…" : job.status === "report" ? "Building report" : job.polishing ? "Polishing" : job.total ? `${(part * 100).toFixed(1)}%` : "Preparing"}{job.eta?.left != null && !stopping(job) ? ` · ≈ ${about(job.eta.left)} left` : ""}</div>
      {waiting > 0 ? <div className="small muted">{waiting} more in the queue</div> : null}
      {job.status === "running" && !stopping(job) ? <button type="button" className="btn" onClick={() => post(`/api/queue/${job.id}/pause`).then(refresh, () => {})}>Pause</button> : null}
    </div>
  );
}

function App() {
  const [route, setRoute] = useState(readRoute);
  const [cat, setCat] = useState<Catalog | null>(null);
  const [runs, setRuns] = useState<Summary[] | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [lost, setLost] = useState(false);
  const [draft, putDraft] = useState<Draft>(loadDraft);
  const load = useLimits();
  const doneBefore = useRef("");
  const setDraft = (d: Draft) => { putDraft(d); try { localStorage.setItem("draft-3", JSON.stringify(d)); } catch { /* the form still works */ } };

  const loadRuns = useCallback(() => get<Summary[]>("/api/runs").then(setRuns, () => setLost(true)), []);
  const refresh = useCallback(async () => {
    try {
      const rows = await get<Job[]>("/api/queue");
      setJobs(rows);
      setLost(false);
      const done = rows.filter((j) => j.status === "done").map((j) => j.id).join();
      if (done !== doneBefore.current) { doneBefore.current = done; loadRuns(); }
    } catch { setLost(true); }
  }, []);
  useEffect(() => {
    const onHash = () => { setRoute(readRoute()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", onHash);
    get<Catalog>("/api/data").then(setCat, () => setLost(true));
    loadRuns();
    refresh();
    const timer = window.setInterval(refresh, 3000);
    return () => { window.removeEventListener("hashchange", onHash); window.clearInterval(timer); };
  }, []);
  useEffect(() => { // "#/new/mage" picks the class
    if (cat && route[0] === "new" && route[1]) {
      const h = cat.heroes.find((x) => x.id === route[1]);
      if (h) setDraft({ ...draft, picks: h.specs.map((s) => `${h.id}/${s.id}`) });
      window.history.replaceState(null, "", "#/new");
    }
  }, [cat, route.join("/")]);

  const again = (s: Settings) => { setDraft(draftOf(s, cat!)); window.location.hash = "#/new"; };
  const page = route[0] ?? "";
  const live = jobs.filter((j) => j.status === "running" || j.status === "report" || j.status === "queued").length;
  const nav = (href: string, on: boolean, text: React.ReactNode, color?: string) => <a key={href} href={href} className={on ? "cur" : ""} aria-current={on ? "page" : undefined} style={color ? { color } : undefined}>{text}</a>;
  const shown = cat?.heroes.filter((h) => runs?.some((r) => r.hero === h.id) || (page === "class" && route[1] === h.id)) ?? [];
  const going = jobs.find((j) => j.status === "running" || j.status === "report");

  return (
    <div className="shell">
      <aside className="side">
        <a className="brand" href="#/">Sunken City</a>
        <nav aria-label="Sections">
          {nav("#/", page === "", "Overview")}
          {nav("#/new", page === "new", "New run")}
          {nav("#/queue", page === "queue", <>Runs{live ? <span className="count">{live}</span> : null}</>)}
        </nav>
        {cat && going ? <Going cat={cat} job={going} refresh={refresh} waiting={live - 1} /> : null}
        <LoadLimits {...load} />
        {shown.length ? <><div className="side-t">Classes</div><nav className="side-classes" aria-label="Classes">{shown.map((h) => nav(`#/class/${h.id}`, page === "class" && route[1] === h.id, h.name, h.color))}</nav></> : null}
      </aside>
      <div className="body">
      {lost ? <div className="lost" role="alert">The app is not responding. Close the window and start it again from the shortcut: an unfinished run has saved its place.</div> : null}
      <main className="page">
        {!cat ? <div className="empty">Loading…</div>
          : page === "new" ? <Form cat={cat} draft={draft} setDraft={setDraft} busy={live > 0} onStarted={() => { window.location.hash = "#/queue"; refresh(); }} />
          : page === "queue" ? <QueueView cat={cat} jobs={jobs} runs={runs ?? []} refresh={refresh} onAgain={again} />
          : page === "class" ? (runs === null ? <div className="empty">Loading…</div> : <ClassView cat={cat} runs={runs} route={route.slice(1)} onAgain={again} reload={loadRuns} />)
          : <Home cat={cat} runs={runs} />}
      </main>
      </div>
    </div>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
