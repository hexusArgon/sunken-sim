# Warlock (O00A)

## Лист
Код: ядро `farm/hybrid/warlock_cl.py`, эталоны `farm/hybrid/fixtures/warlock.json`, один слот: `python3.11 tools/one_slot_gpu.py warlock` → `extract/warlock-one-slot.json` (18 талантов, 337 предметов, 12 глифов). Бой 30 с, 5 целей, броня 15, герой 15 уровня, ранг способностей 1. Спеки: Demonology, Destruction, Affliction (уровень A0LF = 1 / 2 / 3). Классовые предметы I0TS–I0TX. Аномалии: `docs/warlock-anomalies.md`.

Модель перестроена по триггерам карты 2.5.2c 2026-12-23; Python-модель `sunken_sim/warlock.py` удалена после побитовой сверки с ядром (2820 случайных сборок и 2400 эталонов, 0 расхождений). `-DINC_OFF=1` повторяет её; по умолчанию ядро считает и получаемый урон (`docs/defense-model.md`, раздел «Warlock: Part B»).

Голый DPS (2026-12-23): Demonology 191.8, Destruction 166.7, Affliction 195.0 (было 184.2 / 157.0 / 190.5).

## Базовые числа
- INT 69, STR 28, AGI 21 (база 29 / 12 / 9 + 14 × 2.9 / 1.2 / 0.9, вниз); Attribute Bonus A0F6 даёт ещё +4 STR и +4 INT. Основной атрибут INT.
- HP 230 + 15 × STR, мана 175 + 7 × INT. DCS = 18 + 0.75 × INT + урон предметов, × 1.35 под Demonwrath. Своп 1.85, дальность 700, тип атаки Magic.

## Виды урона
- **Атака героя** и **Chaos Bolt** (атака кодом, тип Chaos, × 1.25 по манекену): без типа урона, крит, пробивание предметов, Attack_Increase. Chaos Bolt вызывает эффекты предметов «при атаке».
- **Магический тип**: Haunt, Agony, Immolate, Incinerate, Siphon Life, Rain of Fire, Malefic Hood. Пробивание предметов на них не действует; крит — только с предметом на крит заклинаний.
- **Без типа**: Backdraft (урон того, кто атаковал).
- **Призванные** (Felguard, Imp, Firebolt, Backdraft демонов): Potency, Pet Damage, предметы призванных; крит только на атаках.
- **ENHANCED**: Havoc и клив Demon Rage — только броня (к уже нанесённому урону ещё раз).
- Affliction: + 5 + 0.07 × INT к каждому удару героя, демона и предмета по цели с Agony.

## Способности
- **Haunt A0QW** (7 с, 35 маны; Sinister Gaze −1.5 с), 10 с, броня −2: тик 10 + 0.15 × INT (+ 0.10 × DCS с Drain Soul) раз в 1 / rate; rate = 1 (+ 0.05 + 0.005 × Mastery в Affliction и с Mastery of All, + 0.12 + 0.12 × DCS / 100 с Acceleration). 20% × Luck на Agony за тик. По цели, уже под Haunt, — сразу 10 × rate тиков и Agony.
- **Agony** (12 с; кроме Destruction): тик 5 + 0.10 × INT. Накладывают атаки героя и демонов 5%, Siphon 5%, Haunt 20%, × Luck. Demonology: 20% × Luck за тик — Revel in Pain, + 50% к следующему урону случайного демона.
- **Summon Felguard A0H2** (12 с, 40 маны): Immolate на всех (8 с, раз в 1.5 / rate, 5 + 0.10 × DCS; ещё один тик с шансом крит% × Luck). Felguard: 8 + int(8 + 0.20 × DCS + 0.02 × макс. HP), своп 1.5, 12 с (× 1.2 Skull); в Demonology — два.
- **Demonwrath A0E2** (6 с, 40 маны), 10 с: DCS × 1.35, + 15% скорости атаки (+ 20% Demonic Fury) герою и живым демонам; урон демонов пересчитывается.
- **Backdraft A0QX** (Demonology, Destruction): атака героя с шансом (12%, при крите 30%, + 0.08% × DCS) × Luck (Cremation × 1.2), у демонов вдвое меньше: 20 + 0.40 × DCS по цели, половина остальным. Каждая атака героя его лечит.
- **Chaos Bolt A0QZ** (Destruction, 12 с, 40 маны; мгновенная): следующая атака + (75 + 1.5 × DCS) × (1 + 0.01 × крит); Backdraft героя −0.75 с к откату.
- **Siphon Life** (Affliction, 3 с, 20 маны), канал до 6 с: (85 + 0.65 × INT) / 4 каждые 0.25 / rate с, лечит героя; атаки стоят.
- **Life Tap A0O4** (4 с; мгновенная): −400 HP, +160 маны.

## Таланты
Chaotic Energies: Chaos Bolt × 1.255 (среднее 1.01–1.50). Implosion: Imp с шансом 50% от Backdraft и 20% от тика Siphon, × 0.75 за каждого живого Imp; 7 + int(0.10 × DCS), своп 1.35, 10 с. Rain of Fire: 5 × (1 + половина скорости атаки) волн по 5 + 0.20 × DCS, продлевают Immolate. Grimoire of Service: Felguard на каждый восьмой каст. Withered Soul: −1 броня за наложение Haunt, до −8, до конца боя. Drain Soul: 12% × Luck за тик Haunt на + 5 + 5 × уровень цели к атаке на 6 с. Consumption снижает DPS (своп Felguard × 1.2).

## Ротация
Касты до автоатаки: Felguard → Demonwrath → Haunt → Chaos Bolt → Siphon Life → Life Tap. Берётся лучшая из политик: Haunt в одну цель или по всем; Life Tap на откате или никогда (только если после него остаётся 30% HP); в Affliction — с Siphon Life или без. На 4000 случайных сборок на спек другие сочетания дают в среднем меньше 0.03%.

## Как считаются шансы
Ожидаемым значением, без «накопителей»: Haunt, Agony и Drain Soul — распределения по времени окончания; Backdraft, Havoc и Malefic Hood наносят долю урона; Imp появляется раз в секунду с ожидаемой массой; Revel in Pain — вероятность на демона.

## Допущения
- Уровень цели для Drain Soul равен уровню героя (15).
- Все цели в радиусе Backdraft, Demon Rage и Rain of Fire; герой и демоны бьют цель 1. При одной цели клив Demon Rage достаётся ей самой.
- Скорость Rain of Fire берёт скорость атаки героя в момент каста.
- Havoc: подсказка обещает урон «без учёта брони», но скрипт наносит DAMAGE_TYPE_ENHANCED, поэтому броня применяется.

## Что исправлено против прежней модели
- глиф Fortitude давал STR; по карте — основной атрибут, INT;
- не было +4 STR и +4 INT от Attribute Bonus;
- пробивание брони предметов действовало на заклинания и демонов, а Potency и крит — не по видам урона карты;
- демоны не получали предметов призванных;
- Chaos Bolt и Life Tap занимали время каста; Chaos Bolt не вызывал эффектов предметов;
- лечение от атак (Backdraft) и Demonwrath не возвращало здоровье, потраченное на Life Tap;
- шансы считались целыми срабатываниями: шум между похожими сборками.
