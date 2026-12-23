# Necromancer

> 2026-12-23: правки по карте для всех классов (автоатаки без типа урона, Aruzal, предметы на атаках, предметы призванных, очки Escape) — `docs/defense-model.md`, раздел «Map audit of every GPU class». Таблицы сборок ниже посчитаны до этих правок.

Общие правила боя, предметов и кулдаунов — в `docs/guide.md`. Здесь Necromancer карты Sunken City v2.5.2a. Формулы сняты с триггеров `war3map.j` и объектов `w3a/w3u/w3t` (свой парсер `dump_obj.py`, т.к. `library._parse_objects` ломается на w3a).

Ядро `farm/hybrid/necromancer_cl.py` (Python-модель удалена 2026-12-07, эталоны — `farm/hybrid/fixtures/necromancer.json`) считает ожидаемый урон за 30 секунд на ранге 1, 6 уровень, 5 целей, броня 15, без очков навыков. Однослотовый прогон: `python3.11 tools/one_slot_gpu.py necromancer` (пишет `extract/necromancer-one-slot.json`). Ключ пула классовых вещей — `"Necromancer"` (магазин 135, дроп 190, легендарки 8).

## Лист

Necromancer O00H, тип атаки MAGIC, но типа урона у автоатак и Teeth нет: бонусы магического типа к ним не идут. На 6 уровне STR 21, AGI 15 (uagp нет — допущение), INT 39. Основной атрибут — интеллект. Белый удар 13 + 1d1 = 14, DCS = `14 + 0,75 × INT + урон предметов`. Взмах 1,85 с. Мана `175 + 7 × INT`, здоровье — `max_hp(230, STR)` + предметы.

Спек — уровень A0G4 на `Glyphs_Unit[3]`: 1 Bone, 2 Blood, 3 Essence (Teeth вместо Raise Dead). Таланты — `Talents_Unit[3]`. Глобальных КД у некроманта нет.

## Пайплайны урона

- **Урон некроманта:** `(сырой + Potency + Blood Sacrifice) × типовые бонусы × крит × броня × добивание × 0,88 (Blood Reaper)`. Крит атак — `2,0 + рейтинг`; заклинаний — только со spell crit.
- **Урон призывов:** `(сырой + Potency + Blood Sacrifice + B04D) × (1 + Pet Damage) × крит призыва × броня × добивание`. Крит призыва — база 0, Assassin +50, Beastfury +25, Mark of the Wild +7, рейтинг 2,0 (+0,20 Predaplant Thorn). Типовые бонусы героя не применяются. A042 (Bone, шанс `5 + Mastery`%) — −8 брони цели.
- **Пассив Corpse Explosion:** 1,5% (Blood 3%) × удача на каждый экземпляр урона владельца → взрыв `20 × lvl + 0,35 × INT + 0,01 × maxHP` (Blood ×(1,10 + 0,005 × Mastery)) по всем целям. Считается ожидаемым значением.

## Способности

- **Grim Scythe A0I6** (6 с, 20 маны): через 0,20 с удар по площади 430: `60 × lvl − 20 + 1,5 × INT + 0,04 × maxHP` (I086 ×1,20). I0LC — +30% скорости атаки на 4 с. Скелетам группы — B04D (атаки +15% от последнего пассива GS). I0R7 — 50% × удача пассив за цель; I0OM — 60% × удача взрыв.
- **Пассив Grim Scythe:** на любой атакующий урон некроманта (автоатаки, Teeth, эхо Executor): `10 + 10 × lvl + 0,55 × INT`; I0LF (мана > 20%) +2% maxMana за 0,2% maxMana; Essence ×(1,10 + 0,01 × Mastery); I086 ×1,10.
- **Corpse Explosion A04A** (12 с, 25 маны; I0R8 −2 с): −8% текущего HP, 3 тика (+1 Blood, +1 I0UN) за 1,2 с, каждый — взрыв. I09Q — взрыв до 3 скелетов группы.
- **Tombstone A050** (13 с, 25 маны): 10 с (13 с I0LA), 2 скелета (3 с I0LA, +1 I0R5), I05Z — Assassin / Mage / Executor по спеку. Аура: `8 × lvl + 0,01 × maxHP + 0,01 × maxMana` всем врагам; период `1,5 / (1 + 0,5 при >1 камне + (0,35 + 0,05 × Potency) с I0OK)`.
- **Raise Dead A0FR** (Bone / Blood): тик каждые `1 / (1 + CDR)` с за 3,5 маны; 4 тика (Bone) / 6 тиков → скелет u008.
- **Скелеты:** `6 + R2I(4 × lvl + 0,20 × DCS)` за удар; живут 11 с (14 с I0FI). Взмахи: воин / Executor / Mage 1,8, Assassin 1,53, лучник n05K (I0LB, 25% × удача) 1,2. I0L9 — 5% × удача: `15 × lvl + 0,75 × DCS`.
- **Teeth A0GG** (Essence, 6 с, 20 маны): −8% текущего HP; по попаданию на цель `20 + 0,80 × INT + 0,05 × maxHP` (атака PIERCE, крит, пассив GS), лечит 4% maxHP, A0AS +1 (до +0,48 скорости атаки до конца боя).
- **Transfusion A09V** (5 с, 25 маны): на себя, шар (I0R6 +1): 15% maxHP, B076 6 с; I0L8 +23% скорости атаки, I0LD +5% maxMana и −6% полного КД всех способностей, I0LE +2 тика Raise Dead.
- **Dark Bargain I0OL:** CDR на касте `+0,05 + 0,01 × (100 − HP%) / 2`.

## Ротация и политики

Касты без GCD, каждый в самое раннее готовое время по приоритету Tombstone → Corpse Explosion → Grim Scythe → Teeth → Transfusion; касты проверяются до автоатаки. Перебираются политики: Transfusion вкл / выкл, Raise Dead вкл / выкл (в Essence Raise Dead нет); берётся лучшая.

## Допущения

Raise Dead включён в 0 с бесплатно; все цели в радиусе GS 430 / CE 350 / Teeth; шары подбираются мгновенно; призывы бьют сразу после появления; у манекена нет маны; самоурон Blood Sacrifice без сопротивления магии; эхо Executor — 0,75 × нанесённого (после брони); шансы — ожидаемое значение или детерминированный `_Dither` (лучник).

## Входящий урон и прямой путь (Part B, 2026-12-08)

Манекены бьют некроманта (5% max HP раз в 1 с каждый), модельное лечение 75% max HP каждые 3 с — своё (герой на
Intelligence, Bloodlord's Regalia копит его целиком). Здоровье от этого слоя читают Dark Bargain I0OL (CDR по
потерянному HP) и Blood Sacrifice I057 (пока HP > 25%); самоурон Corpse Explosion / Teeth / Blood Sacrifice — удары
negm_0344 (taken_event, как у DK); лечат шар Transfusion 15%, Teeth 4% на цель, Blood Reaper (каждый пассив Grim
Scythe: 10 + 10 × ранг + 1% HP + 3% маны; плюс раз в 1 с накопленные 3% магического урона героя, если HP < 100%).

Прямой путь (урон по каждому манекену со своей бронёй, пулом и процами) — у сборок с вещью входящего слоя, пулом /
Voodoo, пробиванием, Fire Orb, Sulfuras, Voidseeker I07Y, Iron Cleaver I055 или глифом Blood Violence I0H6; остальные
считаются прежней формулой (с `INC_OFF` все 2760 боёв фикстур бит в бит). Правки по карте на прямом пути:
- пробивание предметов — только атаки (автоатака MAGIC, Teeth PIERCE, эхо Executor MAGIC); заклинания Spells — без;
  Voidseeker на магические заклинания, Iron Cleaver на физические и атаки;
- всплеск Fire Orb: 20 + 0,35 INT + Potency на каждую цель, Glass Cannon, пул, броня 15, Mallet ×1,5;
- Sulfuras: (INT + Potency) магическим, крит заклинаний, пул; эхо — ENHANCED (без Potency, пула, Mallet);
- Blood Reaper ×0,88 и Blood Sacrifice (+0,5% HP) — на любой урон героя, включая предметы; пассив Corpse Explosion
  срабатывает и от урона предметов (кроме DISEASE);
- скелеты — призванные: без предметного пробивания, Mallet ×0,5, предметы призванных — docs/defense-model.md (2026-12-23); Dinokeeper's Warmace (атаки героя при живом
  скелете, удар 1,6 × DCS) и Shugi's Swimsuit (атаки скелетов, 75) идут через урон скелета (Potency, Pet Damage);
- Chromatic Hourglass режет Grim Scythe (Q = A0I6).

## Не считаются

I0MD / I0MC (страницы), I078 Blood Rush (только снижение урона).

## Голый DPS (5 целей)

Bone 197,6 · Blood 220,5 · Essence 258,6.

Лучшие таланты (прирост Bone / Blood / Essence): Essence from Blood +21,7 / +23,2 / +29,1; Lord of the Dead +13,8 / +23,7 / +28,6; Dark Bargain +17,3 / +18,2 / +27,1. Blood Reaper — минус во всех спеках.

Аномалии — `docs/necromancer-anomalies.md`.
