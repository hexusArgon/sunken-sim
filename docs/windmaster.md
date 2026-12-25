# Windmaster (O00Y)

## Лист
Код: ядро `farm/hybrid/windmaster_cl.py`, эталоны `farm/hybrid/fixtures/windmaster.json`, один слот: `python3.11 tools/one_slot_gpu.py windmaster` → `extract/one-slot/windmaster.json` (18 талантов, 335 предметов, 12 глифов). Бой 30 с, 5 целей, броня 15, герой 15 уровня, ранг способностей 1. Спеки: Upheaval, Storm, Combat (уровень A0CC = 1 / 2 / 3). Классовые предметы I0RH–I0RK. Аномалии: `docs/windmaster-anomalies.md`.

Модель перестроена по триггерам карты 2.5.2c 2026-12-23; Python-модель `sunken_sim/windmaster.py` удалена после побитовой сверки с ядром (2280 случайных сборок и 2400 эталонов, 0 расхождений). `-DINC_OFF=1` повторяет её; по умолчанию ядро считает и получаемый урон (`docs/defense-model.md`, раздел «Windmaster: Part B»).

Голый DPS (2026-12-23): Upheaval 568.8, Storm 489.6, Combat 314.5 (было 563.6 / 455.1 / 295.9).

## Базовые числа
- AGI 62, STR 29, INT 26 (база 26 / 13 / 11 + 14 × 2.6 / 1.2 / 1.1, вниз); Attribute Bonus A0PW даёт ещё +4 STR и +4 AGI. Основной атрибут AGI.
- HP 250 + 15 × STR, мана 120 + 7 × INT. DCS = 36 + 0.75 × AGI + урон предметов + 2 за стак Tornado (до 12). Своп 1.60, ближний бой, тип атаки Siege.

## Виды урона
- **Атаки** (автоатака, Skyslash в Upheaval и Combat, срабатывания Piercing Gust, Cyclone с Hurricane): без типа урона, крит, пробивание, Attack_Increase. Skyslash, Piercing Gust и Hurricane — атаки кодом: вызывают эффекты предметов «при атаке».
- **Физический тип**: Tornado, Lightning Rush, Cyclone, Stormrage, Illusions, Skyslash и Windstorm в Storm. Без крита и без пробивания.
- **Без типа**: Windstorm в Upheaval, Charged Blade, Fire Orb.

## Способности
- **Windstorm A0QE** (Upheaval, Storm; 12 с, 20 маны): форма O01K на 4 с (Storm: 4 / (1 + CDR)), урон раз в 0.5 / BTR с: 3 + 7 × уровень + 0.6 × AGI (Storm: + 0.20 × DCS, × (1.05 + 0.006 × Mastery)), × 2 по одиночной цели, итог × 0.5. BTR = 1 + (Upheaval 0.10 + 0.006 × Mastery; Storm CDR; Piercing Gust 0.25 × скорость атаки; Warbeads 0.20). В форме автоатаки не наносят урона, Skyslash и Lightning Rush недоступны, **Tornado доступен**.
- **Upheaval**: каждый урон героя — 3.5% × Luck на сброс отката Windstorm и 3% × Luck на Cyclone. Повторный каст в форме продлевает её ещё на 4 с (темп тиков остаётся от первого каста).
- **Tornado A092** (12 с, 20 маны): 7 + 0.20 × Potency с, болт раз в 0.75 с (Greater Tornado 0.5 с, откат −2 с): 25 + 0.30 × AGI + 0.10 × DCS (Storm 0.30 × DCS), +1 стак.
- **Lightning Rush A01T** (9 с, 15 маны; Eye of the Storm −1.5 с): 75 + 1.20 × DCS по всем (Storm × (1.05 + 0.006 × Mastery); Windwalker Leggings × 1.25); +15% скорости атаки на 4 с (Windflow: × 1.75, 6 с, +10% CDR кастам). Storm: ещё Cyclone.
- **Skyslash A0KT** (6 с, 10 маны; мгновенный): следующая атака (любая, в том числе Piercing Gust и Hurricane) + 100 + DCS; Skyfury × 1.10, после Tornado × 2. Storm: × 1.25 физическим типом и Cyclone.
- **Wind Walk A08D** (Combat; 35 с, 35 маны): 10 с, атаки + 90 урона, + 20% крита, крит сверх 100% идёт в множитель. Крит атаки −0.5 с к откату.
- **Storm Cloud A0CL** (3 с, 0 маны; мгновенный): 0.6 с герой уклоняется от всех атак. Применяется всегда (даёт броски Illusions, заряжает предметы «при касте», с Wind Shift — уклонения).
- **Cyclone**: 40 + 0.40 × AGI + 0.35 × DCS по всем; общий манекен с откатом 1 с, лишние приказы пропадают. Combat: 30% (45% при крите) × Luck за атаку, кроме Cyclone с Hurricane (тип Melee).

## Таланты
Charged Blade: 15% (под Lightning Rush 30%) × Luck, 0.5 × нанесённого урона по трём целям, манекен с откатом 1 с. Wind Shift: каст или уклонение — +40% скорости и +0.40 × AGI двум атакам. Mistral Strikes: атаки по замедленной цели +12%. Shredding Wind: 25% × Luck, × 1.40 и −2 брони на 4 с. Illusions: 50% × Luck за каст вне формы (Lightning Rush — два броска), 25 + DCS + 0.50 × AGI. Stormrage: 25% × Luck на цель Cyclone, 40 + 1.40 × DCS. Gathering Storm: +4% скорости за атаку, до 40%. Fury of the Storm Peaks: +10 Mastery, Cyclone +0.4% за Mastery. Wintergrasp (вампиризм, лечение за уклонение) влияет на DPS только с предметами, зависящими от здоровья.

## Ротация
Касты до автоатаки: Storm Cloud → Wind Walk → Tornado → Skyslash → Lightning Rush → Windstorm. Берётся лучшая из политик: Windstorm раньше остальных или после; Windstorm ждёт атаку со Skyslash или нет. В форме Windstorm применяется снова за 0.3 с до её конца, если откат сброшен.

## Как считаются шансы
Ожидаемым значением: доли урона, вероятность занятости манекенов Cyclone и Charged Blade, распределения Shredding Wind и замедления; Cyclone и Illusions наносятся по сетке 0.25 с.

Сбросы Windstorm в Upheaval решают всю ротацию, поэтому там бой — среднее четырёх прогонов: i-й сброс приходит, когда вероятность «сброса ещё не было» падает до квантиля из таблицы `QUANT`. Таблица подобрана на 24 сборках и проверена на 60 других против 300 случайных прогонов: среднее отклонение 0.5%, среднеквадратичное 1.4%, наибольшее 3.4%.

## Допущения
- Дистанция Lightning Rush 80; все цели в радиусе Cyclone и Windstorm; герой бьёт цель 1; болты Tornado идут по целям по кругу.
- Форма O01K сохраняет атрибуты O00Y (у юнита в карте чуть другие базовые числа) и общий откат Windstorm.
- Faerie fire Shredding Wind ложится на `DamageEventTarget` — цель предыдущего удара.
- Мастерство Upheaval и скорость атаки берутся в момент первого каста формы.

## Что исправлено против прежней модели
- не было +4 STR и +4 AGI от Attribute Bonus;
- атаки получали бонус физического типа, предметы «при атаке» не срабатывали от Skyslash, Piercing Gust и Hurricane;
- «+N Attack Damage» с классовых вещей считалось дважды;
- Hurricane в Combat порождал новые Cyclone; по карте тип Melee исключён (391 → 329 DPS);
- в форме Windstorm нельзя было применять Tornado и сам Windstorm;
- Skyslash и Storm Cloud занимали время каста;
- шансы считались целыми срабатываниями.
