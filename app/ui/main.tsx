import { useCallback, useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { ClassView } from "./class";
import { Draft, Form, draftOf, emptyDraft } from "./form";
import { Home } from "./home";
import { Catalog, Job, Settings, Summary, get } from "./lib";
import { QueueView } from "./queue";

const readRoute = () => window.location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent).filter(Boolean);

function loadDraft(): Draft {
  try { return { ...emptyDraft(), ...JSON.parse(localStorage.getItem("draft") || "{}") }; } catch { return emptyDraft(); }
}

function App() {
  const [route, setRoute] = useState(readRoute);
  const [cat, setCat] = useState<Catalog | null>(null);
  const [runs, setRuns] = useState<Summary[] | null>(null);
  const [jobs, setJobs] = useState<Job[]>([]);
  const [lost, setLost] = useState(false);
  const [draft, putDraft] = useState<Draft>(loadDraft);
  const doneBefore = useRef("");
  const setDraft = (d: Draft) => { putDraft(d); try { localStorage.setItem("draft", JSON.stringify(d)); } catch { /* the form still works */ } };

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

  const again = (s: Settings) => { setDraft(draftOf(s)); window.location.hash = "#/new"; };
  const page = route[0] ?? "";
  const live = jobs.filter((j) => j.status === "running" || j.status === "report" || j.status === "queued").length;
  const nav = (href: string, on: boolean, text: React.ReactNode, color?: string) => <a key={href} href={href} className={on ? "cur" : ""} aria-current={on ? "page" : undefined} style={on && color ? { color } : undefined}>{text}</a>;
  const shown = cat?.heroes.filter((h) => runs?.some((r) => r.hero === h.id) || (page === "class" && route[1] === h.id)) ?? [];

  return (
    <>
      <nav className="topnav" aria-label="Sections">
        {nav("#/", page === "", "Sunken City sims")}
        {nav("#/new", page === "new", "New run")}
        {nav("#/queue", page === "queue", <>Runs{live ? <span className="count">{live}</span> : null}</>)}
        <span className="nav-line" />
        {shown.map((h) => nav(`#/class/${h.id}`, page === "class" && route[1] === h.id, h.name, h.color))}
      </nav>
      {lost ? <div className="lost" role="alert">The app is not responding. Close the window and start it again from the shortcut: an unfinished run has saved its place.</div> : null}
      <main className="page">
        {!cat ? <div className="empty">Loading…</div>
          : page === "new" ? <Form cat={cat} draft={draft} setDraft={setDraft} busy={live > 0} onStarted={() => { window.location.hash = "#/queue"; refresh(); }} />
          : page === "queue" ? <QueueView cat={cat} jobs={jobs} runs={runs ?? []} refresh={refresh} onAgain={again} />
          : page === "class" ? (runs === null ? <div className="empty">Loading…</div> : <ClassView cat={cat} runs={runs} route={route.slice(1)} onAgain={again} reload={loadRuns} />)
          : <Home cat={cat} runs={runs} />}
      </main>
    </>
  );
}

createRoot(document.getElementById("root")!).render(<App />);
