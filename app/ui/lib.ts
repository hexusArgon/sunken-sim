// Shapes of the server's answers (app/server.py) and small helpers.
export type Settings = {
  hero: string; spec: string; top: number; targets: number; boss: boolean; moving: boolean; pool: string; polish: boolean;
  workers: number; shown: number; budget: number; add: string[]; force: string[]; ban: string[]; title: string;
};
export type Item = { name: string; source: string; kind: string; amp: boolean; tip: string };
export type Named = { name: string; tip: string };
export type Hero = { id: string; name: string; label: string; color: string; specs: Array<{ id: string; name: string }> };
export type Catalog = {
  heroes: Hero[]; items: Record<string, Item>; heroItems: Record<string, string[]>; talents: Record<string, Record<string, Named>>;
  glyphs: Record<string, Named>; nameTips: Record<string, Record<string, [string, string]>>; abilityTips: Record<string, string>;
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
export type Preview = { total: number; items: string[]; talents: string[]; glyphs: string[] };

export async function get<T>(path: string): Promise<T> {
  const r = await fetch(path);
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || `ошибка ${r.status}`);
  return body as T;
}
export async function post<T = unknown>(path: string, value: unknown = null, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json", "X-Sunken-Sims": "1" }, body: JSON.stringify(value), signal });
  const body = await r.json();
  if (!r.ok) throw new Error(body.error || `ошибка ${r.status}`);
  return body as T;
}

export const DEFAULTS: Omit<Settings, "hero" | "spec"> = {
  top: 150, targets: 5, boss: false, moving: false, pool: "mixed", polish: true, workers: 4, shown: 20, budget: 0, add: [], force: [], ban: [], title: "",
};
export const POOL_NAME: Record<string, string> = { mixed: "Shop + drop", shop: "Только Shop", drop: "Только drop" };
export const num = (v: number) => Math.round(v).toLocaleString("ru-RU");
export const num1 = (v: number) => v.toLocaleString("ru-RU", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
export function span(seconds: number | null | undefined): string {
  if (seconds == null) return "—";
  const m = Math.floor(seconds / 60);
  if (m < 1) return `${Math.round(seconds)} с`;
  return m >= 60 ? `${Math.floor(m / 60)} ч ${String(m % 60).padStart(2, "0")} мин` : `${m} мин`;
}
// A forecast is not known to the minute: 7 мин, 45 мин, 1 ч 20 мин, 14 ч.
export function about(seconds: number): string {
  const m = seconds / 60;
  if (m < 1) return "меньше минуты";
  const step = m < 10 ? 1 : m < 180 ? 5 : m < 600 ? 10 : 60;
  const r = Math.max(1, Math.round(m / step) * step);
  if (r < 60) return `${r} мин`;
  const h = Math.floor(r / 60), rest = r % 60;
  if (h >= 48) return `${Math.floor(h / 24)} д ${h % 24} ч`;
  return rest ? `${h} ч ${rest} мин` : `${h} ч`;
}
export function until(seconds: number): string {
  const t = new Date(Date.now() + seconds * 1000), now = new Date();
  const clock = t.toLocaleTimeString("ru-RU", { hour: "2-digit", minute: "2-digit" });
  return t.toDateString() === now.toDateString() ? clock : `${t.toLocaleDateString("ru-RU", { day: "2-digit", month: "2-digit" })} ${clock}`;
}
export function big(v: number): string {
  const f = (x: number) => x.toLocaleString("ru-RU", { maximumFractionDigits: x < 10 ? 1 : 0 });
  return v >= 1e9 ? `${f(v / 1e9)} млрд` : v >= 1e6 ? `${f(v / 1e6)} млн` : v >= 1e4 ? `${f(v / 1e3)} тыс.` : num(v);
}
export const day = (t: number) => new Date(t * 1000).toLocaleString("ru-RU", { day: "2-digit", month: "2-digit", year: "2-digit", hour: "2-digit", minute: "2-digit" });
export function plural(n: number, one: string, few: string, many: string): string {
  const a = n % 10, b = n % 100;
  return `${num(n)} ${a === 1 && b !== 11 ? one : a >= 2 && a <= 4 && (b < 12 || b > 14) ? few : many}`;
}
export const foes = (s: Settings) => `${plural(s.targets, "цель", "цели", "целей")}${s.boss ? ", боссы" : ""}${s.moving ? ", герой в движении" : ""}`;
export const conditions = (s: Settings) => `${s.targets}/${s.boss ? 1 : 0}/${s.moving ? 1 : 0}`;
