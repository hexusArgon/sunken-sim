# Tidewarrior (H01H)

## Лист
Код: ядро `farm/hybrid/tidewarrior_cl.py`, эталоны `farm/hybrid/fixtures/tidewarrior.json`, один слот: `python3.11 tools/one_slot_gpu.py tidewarrior` → `extract/tidewarrior-one-slot.json` (15 талантов, 331 предмет, 12 глифов). Бой 30 с, 5 целей, броня 15, герой 15 уровня, ранг способностей 1. Спеки: Myrmidon, Guardian (уровень A0JA = 1/2). Классовых предметов в карте нет. Аномалии: `docs/tidewarrior-anomalies.md`.

Модель перестроена по триггерам карты 2.5.2c 2026-12-23; Python-модель `sunken_sim/tidewarrior.py` удалена после побитовой сверки с ядром (2000 случайных сборок, 0 расхождений). `-DINC_OFF=1` повторяет её; по умолчанию ядро считает и получаемый урон (`docs/defense-model.md`, раздел «Tidewarrior: Part B»).

Голый DPS (2026-12-23): Myrmidon 207.3, Guardian 210.2.

## Базовые числа
- STR 62, AGI 31, INT 26 (база 26 / 13 / 11 + 14 × 2.6 / 1.3 / 1.1, вниз); Amplify Damage A0HI даёт ещё +5 STR и +5 AGI. Основной атрибут STR.
- HP 300 + 15 × STR, мана 120 + 7 × INT, броня 4 + 0.1 × AGI. DCS = 23 + 0.75 × STR + урон предметов, своп 1.85 (Myrmidon × 0.95), ближний бой.
- Крит: +12 от пассивки Serpentine Fury на каждом ударе героя.

## Виды урона
- **Атаки** (автоатака, доп. атака пассивки Tidal Strike): без типа урона, крит, пробивание предметов, Attack_Increase (Shipwrecker, Wrath of Azshara, предметы).
- **Заклинания** (Tidal Strike при крите < 25, Tail Slam, Magic Trident): магический тип, без пробивания, крит только с предметом на крит заклинаний.
- **Призванные** (мурлоки, их Amplify Damage и Octopus, The One From Below, щупальца): без типа, Potency, Pet Damage, предметы призванных, крит призванных только на атаках. Guardian: −4 брони по целям под Fear From Below, только на атаках (Amplify Damage и Octopus — заклинания, без этого).
- **Coastal Swing**: 17% нанесённого урона по каждой другой цели, ENHANCED — броня режет ещё раз.
- **Ocean Pressure** умножает весь урон игрока, кроме ENHANCED: × 1.30 по оглушённым, × 1.10 под Fear From Below или Chill.
- То, что наносят обработчики атаки, выполняется после неё (очередь DamageEngine).

## Способности
- **Tidal Strike A0BT** (6 с, 10 маны): следующая атака. Крит < 25: отдельный удар (20 + 70 + 2 × STR) × (1 + AGI / 500). Крит ≥ 25: к атаке +0.70 × [100 + 2.25 × STR × (1 + AGI / 500)], с Rising Tides +2 стака.
- **Пассивка Tidal Strike**: 7 + 1 + 0.05 × AGI + 0.20 × бонусная AGI + 0.35 × Mastery %, +5 под Fear From Below, без Luck: ещё одна атака 1.0 × DCS со всеми эффектами; сама себя не вызывает.
- **Amplify Damage A0HI**: +1 стак за атаку героя (до 8; Rising Tides 35% на второй). Атака мурлока при ≥ 2 стаках тратит 2: 45 + 0.25 × DCS + 0.20 × STR.
- **Tail Slam A0D8** (9 с, 15 маны): 20 + 1.40 × DCS + 0.60 × STR по всем, оглушение 1.5 с (манекены в это время не бьют). Myrmidon: следующая атака +25 + 10 × уровень. Guardian: +4 стака.
- **Call of the Sea A0B7** (10 с, 20 маны, канал 0.75 с): 2 мурлока без таймера жизни, 5 + int(0.30 × DCS), своп 1.4. Sea Hunter A0K7: 30 маны мурлока, +20% крита на 10 с. Mark of the Wild даёт мурлокам +40 маны.
- **The One From Below A089** (18 с, 30 маны, канал 0.75 с): 8 с (Guardian 10 с), 4 атаки в секунду по 3 + 0.15 × DCS, аура Fear From Below.
- **Serpentine Fury A0MD** (12 с, 15 маны): +25% скорости атаки на 8 с (Myrmidon +40%).

## Таланты
Coastal Swing, Magic Trident (15 + 0.20 × STR + 5% макс. маны на атаку), Shipwrecker (каждая 5-я атака: верный крит и Attack_Increase + шанс крита), Ocean Pressure, Aspect of the Angler (мурлоки +10% крита, каждый их крит +4% скорости атаки героя, до 8), Aspect of the Octopus (4 + 0.3 × AGI + 0.3 × INT на атаку мурлока), Rising Tides (стаки, аура +10% скорости атаки герою и мурлокам), Storm Trident (скорость атаки +1% за каждые 5% недостающего здоровья цели), Treasures of Atlantis (Mastery 10 + 8 × реликвия), Advanced Evolution (Mur'gul: своп 1.1, −2 брони цели), Spawn Gorloc (второй мурлок без Sea Hunter — DPS ниже).

От получаемого урона и здоровья: Kraken's Lair (щупальца, +30 DPS голому герою), Wrath of Azshara (+40% к атакам при здоровье ≤ 40%), Ocean Shield (тратит ману — DPS ниже), Coral Trident (лечение на атаке: нужно Bloodlord's Regalia и подобным).

## Ротация
Касты до автоатаки: Call of the Sea → The One From Below → Tail Slam → Tidal Strike → Serpentine Fury. Берётся лучшая из четырёх политик: Serpentine Fury да / нет × перепризыв мурлоков по откату / один раз.

## Допущения
- Все цели стоят в радиусе Tail Slam и ауры; герой и мурлоки бьют цель 1; удары The One From Below идут по целям по кругу, первый — сразу при появлении.
- Каждая из четырёх копий Phoenix Fire бьёт раз в секунду.
- Игрок держит Sea Hunter на мурлоках.
- У манекенов нет маны (Octopus без × 1.5).
- Щупальце бьёт первый раз через 0.25 с после появления; его оглушение 0.5 с не задерживает удары манекена.
- Шансы пассивки Tidal Strike и Rising Tides — накопители; урон доп. атак приведён к ожидаемому числу. Стаки Angler — ожидаемые.

## Что исправлено против прежней модели
- автоатаки и урон мурлоков получали бонус физического типа (у них нет типа);
- Coastal Swing не резался бронёй второй раз;
- Amplify Damage и Octopus получали −4 брони Guardian;
- «+N Attack Damage» с предметов считалось дважды;
- базовая AGI 13, а не 12.5; тотальная Luck бралась и из текста эффектов;
- Rising Tides и предметы на скорость призванных действуют на мурлоков (A0QG им выдаёт триггер Summons_AS);
- Frenzy, Silent Messenger, Aruzal, предметы призванных, Potency Fire Orb и Sulfuras; Sulfuras критовал без предмета на крит заклинаний.
