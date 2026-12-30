import { useEffect, useRef, useState } from "react";
import { Limits, get, post } from "./lib";

const ROWS: Array<[keyof Limits, string, string]> = [["gpu", "Graphics card", "It rests after every launch"], ["cpu", "Processor", "Fewer threads work"]];

// How much of the computer the runs may use. Counts at once, also for the run that goes.
export function useLimits() {
  const [limits, setLimits] = useState<Limits | null>(null);
  const [error, setError] = useState("");
  const timer = useRef(0);
  useEffect(() => { get<Limits>("/api/limits").then(setLimits, () => {}); }, []);
  const change = (part: Partial<Limits>) => {
    const next = { ...limits!, ...part };
    setLimits(next);
    window.clearTimeout(timer.current); // a slider sends its last place only
    timer.current = window.setTimeout(() => { post<Limits>("/api/limits", next).then(() => setError(""), (e) => setError((e as Error).message)); }, 250);
  };
  return { limits, change, error };
}

export function LoadLimits({ limits, change, error }: ReturnType<typeof useLimits>) {
  if (!limits) return null;
  return (
    <section className="limits" aria-label="Load limits">
      <div className="limits-t">Load limits</div>
      {ROWS.map(([key, name, how]) => (
        <label key={key} title={how}>
          <span><span>{name}</span><b className="mono">{limits[key] >= 100 ? "no limit" : `${limits[key]}%`}</b></span>
          <input type="range" min={10} max={100} step={5} value={limits[key]} aria-valuetext={limits[key] >= 100 ? "no limit" : `${limits[key]}%`} onChange={(e) => change({ [key]: Number(e.target.value) })} />
        </label>
      ))}
      <div className="muted small">{error ? <span className="bad">{error}</span> : "Lower is cooler, quieter and slower. Works at once, also during a run. Same results."}</div>
    </section>
  );
}
