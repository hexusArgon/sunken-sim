import { Plan, Speed, about, big, plural, until } from "./lib";

// Time and size of the chosen runs, and how the time is known.
export function TimeCard({ plan, speed, count, busy, name, measure, stop }: {
  plan: Plan | null; speed: Speed | null; count: number; busy: boolean; name: (p: string) => string; measure: () => void; stop: () => void;
}) {
  const src = plan?.sources;
  const loose = plan ? plan.missing + (src ? src.near + src.rough : 0) : 0;
  const measuring = speed?.measuring;
  let how = "";
  if (src && !plan!.missing) {
    if (!loose) how = src.measure ? "Based on this computer's measured speed." : "Based on past runs on this computer.";
    else if (loose === count) how = src.rough ? "Rough estimate: the speed of these specializations is not measured yet." : "Estimated from another number of targets.";
    else how = `The estimate is rough for ${loose} of ${plural(count, "specialization")}.`;
  }
  return (
    <section className="card" aria-live="polite">
      <div className="card-head">
        <h2 className="card-title">How long it takes</h2>
        {speed?.device ? <div className="card-aside muted small">{speed.device.replace(/ \(.*/, "")} · {speed.known.length} of 59 measured</div> : null}
      </div>
      {plan?.seconds != null ? (
        <div className="time-main">
          <div><div className="time-v">≈ {about(plan.seconds)}</div><div className="muted small">{plan.missing ? `without ${plural(plan.missing, "run")}` : `from ${about(plan.low!)} to ${about(plan.high!)}`}</div></div>
          <div><div className="time-v">{until(plan.seconds)}</div><div className="muted small">finish time if started now{busy ? ", not counting the queue" : ""}</div></div>
          <div><div className="time-v">{big(plan.fights!)}</div><div className="muted small">fights{count > 1 ? ` in ${plural(count, "run")}` : ""}</div></div>
        </div>
      ) : !measuring ? <div className="muted">{count ? "The speed of this computer is not measured yet." : "Choose a specialization to see the time."}</div> : null}
      {how ? <div className="muted small">{how}</div> : null}
      {speed?.note ? <div className="bad small">{speed.note}</div> : null}
      {measuring || (speed?.waiting ?? 0) > 0 ? (
        <div className="time-act">
          <span className="small">{measuring ? `Measuring speed: ${name(measuring)}` : "Will measure when the runs are done"}{speed!.waiting && measuring ? `, ${speed!.waiting} more` : ""}…</span>
          <button type="button" className="btn" onClick={stop}>Stop</button>
        </div>
      ) : loose ? (
        <div className="time-act">
          <button type="button" className="btn" onClick={measure}>{plan?.seconds != null ? `Measure precisely${loose > 1 ? ` (${loose})` : ""}` : "Measure speed"}</button>
          <span className="muted small">{busy ? "Starts when the runs are done." : "A short test on the graphics card for each specialization."}</span>
        </div>
      ) : null}
    </section>
  );
}
