// Shapes of the server's answers (app/server.py) and small helpers.
export type Settings = {
  hero: string; spec: string; top: number; targets: number; boss: boolean; moving: boolean; pool: string; polish: boolean;
  workers: number; shown: number; budget: number; add: string[]; force: string[]; ban: string[];
  on: string[]; off: string[]; // talents and glyphs switched by hand against the default choice
  title: string;
};
export type Item = { name: string; source: string; kind: string; amp: boolean; tip: string };
export type Named = { name: string; tip: string };
export type Hero = { id: string; name: string; color: string; specs: Array<{ id: string; name: string }> };
export type Catalog = {
  heroes: Hero[]; items: Record<string, Item>; heroItems: Record<string, string[]>; talents: Record<string, Record<string, Named>>;
  glyphs: Record<string, Named>;
  gains: Record<string, Record<string, number[]>>; // item alone on the bare hero, percent, by the class's spec order
  pays: Record<string, Record<string, Record<string, [number, string, number?]>>>; // hero, spec, talent or glyph: gain in percent, its partner ("" = alone), targets when not 5
  nameTips: Record<string, Record<string, [string, string]>>; abilityTips: Record<string, string>;
};
export type Summary = {
  id: string; hero: string; spec: string; settings: Settings; old: boolean; finished: number; seconds: number | null; level: number;
  targets: number; top: number | null; done: number;
  pools: Record<string, { dps: number; sources: Array<[string, number]>; items: string[] }>;
};
export type Job = {
  id: string; settings: Settings; status: "queued" | "running" | "report" | "paused" | "failed" | "done"; note: string; seconds: number;
  created: number; finished?: number; total?: number; done?: number; polishing?: boolean; line?: string; best?: string; left?: string;
  eta?: { left: number | null; source: Source | "pace" } | null; forecast?: { seconds: number; source: Source; fights: number } | null;
};
export type Source = "run" | "measure" | "near" | "rough";
export type Plan = {
  runs: Array<{ seconds: number; low: number; high: number; source: Source; fights: number } | null>; missing: number;
  seconds?: number; low?: number; high?: number; fights?: number; sources?: Record<Source, number>;
};
export type Speed = { device: string; known: string[]; waiting: number; measuring: string | null; note: string; runs: number };
export type Preview = { total: number; items: string[] };

export async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || `error ${r.status}`);
  return body as T;
}
export async function post<T = unknown>(path: string, value: unknown = null, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Sunken-Sims": "1" }, body: JSON.stringify(value), signal });
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || `error ${r.status}`);
  return body as T;
}

export const DEFAULTS: Omit<Settings, "hero" | "spec"> = {
  top: 150, targets: 5, boss: false, moving: false, pool: "mixed", polish: true, workers: 4, shown: 20, budget: 0, add: [], force: [], ban: [], on: [], off: [], title: "",
};
export const POOL_NAME: Record<string, string> = { mixed: "Shop + drop", shop: "Shop only", drop: "Drops only" };
export const num = (v: number) => Math.round(v).toLocaleString("en-US");
export const num1 = (v: number) => v.toLocaleString("en-US", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
export function span(seconds: number | null | undefined): string {
  if (seconds == null) return "—";
  const m = Math.floor(seconds / 60);
  if (m < 1) return `${Math.round(seconds)} s`;
  return m >= 60 ? `${Math.floor(m / 60)} h ${String(m % 60).padStart(2, "0")} min` : `${m} min`;
}
// A forecast is not known to the minute: 7 min, 45 min, 1 h 20 min, 14 h.
export function about(seconds: number): string {
  const m = seconds / 60;
  if (m < 1) return "less than a minute";
  const step = m < 10 ? 1 : m < 180 ? 5 : m < 600 ? 10 : 60;
  const r = Math.max(1, Math.round(m / step) * step);
  if (r < 60) return `${r} min`;
  const h = Math.floor(r / 60), rest = r % 60;
  if (h >= 48) return `${Math.floor(h / 24)} d ${h % 24} h`;
  return rest ? `${h} h ${rest} min` : `${h} h`;
}
export function until(seconds: number): string {
  const t = new Date(Date.now() + seconds * 1000), now = new Date();
  const clock = t.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  return t.toDateString() === now.toDateString() ? clock : `${t.toLocaleDateString("en-GB", { day: "numeric", month: "short" })} ${clock}`;
}
export function big(v: number): string {
  const f = (x: number) => x.toLocaleString("en-US", { maximumFractionDigits: x < 10 ? 1 : 0 });
  return v >= 1e9 ? `${f(v / 1e9)} B` : v >= 1e6 ? `${f(v / 1e6)} M` : v >= 1e4 ? `${f(v / 1e3)} K` : num(v);
}
export const day = (t: number) => new Date(t * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
export const plural = (n: number, one: string, many = one + "s") => `${num(n)} ${n === 1 ? one : many}`;
export const foes = (s: Settings) => `${plural(s.targets, "target")}${s.boss ? ", bosses" : ""}${s.moving ? ", moving hero" : ""}`;
export const conditions = (s: Settings) => `${s.targets}/${s.boss ? 1 : 0}/${s.moving ? 1 : 0}`;
