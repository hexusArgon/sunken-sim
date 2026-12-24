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
    if (!loose) how = src.measure ? "Скорость этого компьютера измерена." : "По прошлым прогонам на этом компьютере.";
    else if (loose === count) how = src.rough ? "Грубая оценка: скорость этих специализаций ещё не измерена." : "Оценка по другому числу целей.";
    else how = `Для ${plural(loose, "специализации", "специализаций", "специализаций")} из ${count} оценка грубая.`;
  }
  return (
    <section className="card" aria-live="polite">
      <div className="card-head">
        <h2 className="card-title">Сколько займёт</h2>
        {speed?.device ? <div className="card-aside muted small">{speed.device.replace(/ \(.*/, "")} · измерено {speed.known.length} из 59</div> : null}
      </div>
      {plan?.seconds != null ? (
        <div className="time-main">
          <div><div className="time-v">≈ {about(plan.seconds)}</div><div className="muted small">{plan.missing ? `без ${plural(plan.missing, "прогона", "прогонов", "прогонов")}` : `от ${about(plan.low!)} до ${about(plan.high!)}`}</div></div>
          <div><div className="time-v">{until(plan.seconds)}</div><div className="muted small">закончится, если начать сейчас{busy ? ", без учёта очереди" : ""}</div></div>
          <div><div className="time-v">{big(plan.fights!)}</div><div className="muted small">боёв{count > 1 ? ` в ${plural(count, "прогоне", "прогонах", "прогонах")}` : ""}</div></div>
        </div>
      ) : !measuring ? <div className="muted">{count ? "Скорость этого компьютера ещё не измерена." : "Выбери специализацию, и здесь появится время."}</div> : null}
      {how ? <div className="muted small">{how}</div> : null}
      {speed?.note ? <div className="bad small">{speed.note}</div> : null}
      {measuring || (speed?.waiting ?? 0) > 0 ? (
        <div className="time-act">
          <span className="small">{measuring ? `Измеряю скорость: ${name(measuring)}` : "Измерю, когда закончатся прогоны"}{speed!.waiting && measuring ? `, ещё ${speed!.waiting}` : ""}…</span>
          <button type="button" className="btn" onClick={stop}>Остановить</button>
        </div>
      ) : loose ? (
        <div className="time-act">
          <button type="button" className="btn" onClick={measure}>{plan?.seconds != null ? `Измерить точнее${loose > 1 ? ` (${loose})` : ""}` : "Измерить скорость"}</button>
          <span className="muted small">{busy ? "Начнётся, когда закончатся прогоны." : "Короткая проба на видеокарте для каждой специализации."}</span>
        </div>
      ) : null}
    </section>
  );
}
