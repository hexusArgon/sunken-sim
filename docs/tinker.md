# Tinker (N03Y)

## Лист
Код: ядро `farm/hybrid/tinker_cl.py`, эталоны `farm/hybrid/fixtures/tinker.json`, один слот: `python3.11 tools/one_slot_gpu.py tinker` → `extract/tinker-one-slot.json` (16 талантов из 18, 335 предметов, 12 глифов). Бой 30 с, 5 целей, броня 15, герой 15 уровня, ранг способностей 1. Спеки: Engineering, Demolitions, Nanotech (уровень A0NB = 1 / 2 / 3). Классовые предметы I0S3–I0S6. Аномалии: `docs/tinker-anomalies.md`.

Модель перестроена по триггерам карты 2.5.2c 2026-12-23; Python-модель `sunken_sim/tinker.py` удалена после побитовой сверки с ядром (2340 случайных сборок и 2400 эталонов, 0 расхождений). `-DINC_OFF=1` повторяет её; по умолчанию ядро считает и получаемый урон (`docs/defense-model.md`, раздел «Tinker: Part B»).

Голый DPS (2026-12-23): Engineering 223.3, Demolitions 271.7, Nanotech 231.7.

## Базовые числа
- STR 57, AGI 24, INT 38 (база 24 / 10 / 16 + 14 × 2.4 / 1.0 / 1.6, вниз); Attribute Bonus A0F6 даёт ещё +4 STR и +4 INT. Основной атрибут STR.
- HP 300 + 15 × STR, мана 120 + 7 × INT. DCS = 13 + 0.75 × STR + урон предметов, своп 2.00, дальность 600; Exosuit N04I — ближний бой.
- Рост STR и AGI за уровень и своп 2.00 в карте не заданы: это значения базового юнита Ntin.

## Виды урона
- **Атака героя**: без типа, крит, пробивание предметов, Attack_Increase.
- **Физический тип**: Homing Missiles, взрыв Suicide Goblin, Napalm. **Магический тип**: Ion Grenade, Lightning Rod, Electric Discharge, ракеты в Exosuit. Пробивание предметов на заклинания не действует; крит — только магический урон с предметом на крит заклинаний.
- **Призванные** (гоблины, турели, Zap, в Engineering и ракеты турелей): без типа, Potency, Pet Damage (Engineering: ещё + текущая мана / 50 %), предметы призванных, крит только на атаках. Repeater Cannon +10% и Clockwork Belt +30% складываются в общий пул DamageIncrease.
- **Наноботы** (A0BZ): не вызывают эффектов предметов и Master Engineer, но Overclocking получают.

## Способности
- **Pocket Factory A0BR** (21 с, 50 маны; Welding Mask −5 с, Advanced Production −3 с): гоблин каждые 0.45 с, 5 штук (6 с Advanced Production), живут 21 с, 3 + int(0.18 × DCS), своп 1.3.
  - Engineering: Clockwerk (100 маны, +1 в секунду). Zap: 60 маны, 5 с, 10 + 10% макс. маны Tinker, × 1.30 по Ionized. Атаки гоблинов и турелей +2 + 0.30 × Mastery.
  - Demolitions: Suicide n05R — удар 1 + Potency, затем взрыв 20 + DCS по всем целям от героя, 50% Napalm.
  - Nanotech: наноботы, мана с 0; Ion Grenade забирает её в урон в момент взрыва.
- **Master Engineer A0C1** (Engineering, Demolitions): каждый урон игрока, кроме DISEASE и наноботов, — 1.5% × Luck на гоблина на 10.5 с, пока гоблинов меньше 18.
- **Ion Grenade A0QQ** (15 с, 25 маны; кроме Demolitions): 60 + 1.2 × STR + 1.6 × INT + мана наноботов; Nanotech × (1.05 + 0.006 × Mastery); Exosuit × (1 + 0.004 × STR) × (1 + 0.002 × INT); × 1.25 по Ionized. Ionized 7 с, оглушение 1.5 с (манекены не бьют).
- **Homing Missiles A02T** (4 с, 10 маны): 5 ракет (+2 Cluster Rockets, +2 Box, + Wrist Launcher; не больше 13, с Box 15), 15 + 0.20 × DCS + 0.15 × STR от героя; Demolitions × (1.10 + 0.01 × Mastery), 20% Napalm. Каждое попадание −0.4 с к откату Ion Grenade.
- **Minigun Sentry A00C** (5 с, 15 маны): 20 с, 15 + int(0.10 × DCS), своп 1.0, не больше 2 (3 с Pocket Turret). 25% × Luck на одну ракету (в Engineering её урон наносит турель, без типа; откат Ion Grenade она не сокращает).
- **Reinforce A0C0** (10 с, 25 маны): гоблинам +15% макс. маны; мгновенная, атаку не прерывает; лечит Tinker 4 с (важно только предметам от здоровья).
- **Napalm A0C2** (Demolitions): атака 35%, взрыв 50%, ракета 20%, турель 15% (+5 Flammable Rounds), × Luck; 5 с, раз в секунду 5 + 0.25 × DCS + (1 + 0.04 × DCS) × стаки, не больше 75 × уровень.
- **Exosuit A0A5** (Nanotech): ракеты магические, множители Ion Grenade.

## Таланты
Не оцениваются Nano Deconstruction (лечение при смертельном уроне) и Rocket Boots (Potency только в движении). Lightning Rod — 30% × Luck за каст, 40 + 1.25 × STR + 1.25 × INT по всем. Overclocking — 20% (30% по Ionized и в Exosuit) × Luck на +50% скорости атаки на 4 с герою, гоблину или турели. Master Gambler — +2% Luck за секунду, до 30%, в том числе для предметов. Shieldtronic Gear — Clockwerk × 0.75, DPS ниже.

## Ротация
Касты до автоатаки: Exosuit → Pocket Factory → Minigun Sentry → Ion Grenade → Homing Missiles → Reinforce. Nanotech считается с Exosuit и без него, берётся лучшее. Reinforce применяется всегда, ракеты пускаются по площади: на 2700 случайных сборках другие варианты ни разу не были лучше.

## Как считаются шансы
Ожидаемым значением, без «накопителей»: ракета турели и Lightning Rod наносят долю урона; Napalm и Overclocked на герое — распределения по времени окончания; гоблины Master Engineer появляются раз в секунду с ожидаемой массой; сброс отката Rocketpack — ожидаемый остаток отката. Накопитель остался только у Overclocking гоблинов и турелей.

## Допущения
- Все цели в радиусе взрывов; герой, гоблины и турели бьют цель 1.
- Гоблины бьют сразу после появления, Suicide Goblin взрывается через 1 с.
- Ion Grenade: 0.70 с полёта (в Exosuit 0.35 с). Ракеты: 1.0 с запуска (Rocketpack 0.6 с) + 600 / 750 с полёта (в Exosuit 100 / 750). Турель стоит в 400 от цели.
- Манекен не Heavy / Hero / Divine: Repeater Cannon +10%, а не +50%.
- Zap не отнимает у гоблина время атаки.

## Что исправлено против прежней модели
- атаки гоблинов и турелей получали бонус физического типа, а Zap, гоблины и турели — бонусы предметов, которые действуют только на героя;
- в Engineering урон Homing Missiles наносила турель; по карте — сам Tinker, турель наносит только ракеты со своих атак;
- ракеты турелей сокращали откат Ion Grenade (лишняя граната за бой: главная причина падения голого DPS);
- пробивание брони предметов действовало на заклинания, крит заклинаний — на физический урон;
- «+N Attack Damage» с предметов считалось дважды;
- наноботы не получали Overclocking, гоблинам с маной давался крит Mark of the Wild;
- не было удара Suicide Goblin и предметов призванных; Reinforce занимал время каста;
- редкие шансы (Master Engineer, Rocketpack) считались целыми срабатываниями: до ±10 DPS шума между похожими сборками.
