# Warrior

> 2026-12-23: правки по карте для всех классов (автоатаки без типа урона, Aruzal, предметы на атаках, предметы призванных, очки Escape) — `docs/defense-model.md`, раздел «Map audit of every GPU class». Таблицы сборок ниже посчитаны до этих правок.

Общие правила боя, предметов и кулдаунов — в `docs/guide.md`. Здесь Warrior карты Sunken City v2.5.2a. Формулы сняты с триггеров.

Ядро `farm/hybrid/warrior_cl.py` считает ожидаемый урон за 30 секунд на ранге 1, 15 уровень, броня манекенов 15. Python-модель переписана по триггерам карты 2026-12-18 (раздел «Модель по карте») и удалена после совпадения ядра до бита; эталоны — `farm/hybrid/fixtures/warrior.json`. Однослотовый прогон: `python3.11 tools/one_slot_gpu.py warrior`.

## Лист

Warrior O00F. Сила 30 + 3,0, ловкость 12 + 1,2, интеллект 8 + 0,8. На 6 уровне 45 силы, 18 ловкости, 12 интеллекта. Белый удар 24 + 1 = 25, плюс `0,75 × сила`. Взмах 1,85 с. Мана `120 + 7 × интеллект`. Здоровье `300 + 15 × сила`. Броня `4 + 0,1 × ловкость` плюс броня вещей.

Скорость атаки: бонус вещей плюс 0,4% за ловкость, потолок от −80% до +400%. DCS_Damage — показанный урон атаки, то есть строка силы атаки листа. Battle Shout добавляет к DCS на время бафа.

## Панель

Уровень A0KO. 1 — Protection, 2 — Arms, 3 — Fury.

| Способность | Код | База, ранг 1 |
|---|---|---|
| Ignore Pain | A0KN | 8 с, 15 маны, защита (в DPS не жмётся) |
| Battle Shout | A0E9 | 10 с (Protection −2 с), 10 маны, баф 4 с: +25 AD |
| Whirlwind | A0LL | 8 с, 15 маны, круг 275 |
| Bloodthirst | A0CS | 6 с, 10 маны, одна цель + следующий удар |
| Demoralizing Shout | A0LU | 10 с (Protection −2 с), 10 маны; урон только в Arms |

Каст общий: эффект через 0,15 с, ещё 0,30 с герой не атакует и не начинает следующий каст. Кулдаун начинается в момент нажатия. Пять целей стоят в одной точке. Порядок кнопок: Battle Shout, Whirlwind, Bloodthirst, Demoralizing Shout (Arms).

## Специализации

| Спек | Уровень | Урон |
|---|---|---|
| Protection | A0KO = 1 | Ignore Pain absorb +40 (+8 × Mastery). Кулдауны Battle/Demo Shout −2 с |
| Arms | A0KO = 2 | Bloodthirst и Whirlwind × `(1 + (0,10 + 0,006 × Mastery) × WarriorMastery_Multiplier)`. Demo Shout бьёт `20 + 0,25 × DCS + 0,05 × max HP` по площади |
| Fury | A0KO = 3 | Удар Bloodthirst + `15 + 2 × Mastery`. Enraged Regeneration также даёт +10% крита и +15% AS |

Weapons Master (I0GR): `WarriorMastery_Multiplier = 1,40` и +10 Mastery.

## Урон

Ранг 1. Potency, тип урона, крит и броня — общие правила сима. Ниже сырой кусок из триггера, до них.

| Источник | Формула |
|---|---|
| Автоатака | `DCS` (Normal). Cleave Whirlwind: шанс `30 + 5 × ранг`%, доля `40%` (`50%` пока WW на КД) по остальным целям |
| Bloodthirst | `75 × ранг + 0,50 × DCS + 0,05 × max HP` (+ `0,75 × сила` с Pain Train). Physical. Вешает флаг следующего удара |
| Bloodthirst (удар) | `20 + 20 × ранг + 0,75 × DCS` (+ Fury `15 + 2 × Mastery`). Normal Attack |
| Whirlwind | `65 × ранг − 10 + 0,75 × DCS` (+ `0,50 × сила` с Pain Train). Physical, все цели в 275 |
| Battle Shout → DCS | без Warcry: `+10 + 15 × ранг`; с Warcry: `+15 + 20 × ранг` на 4 с (баф B063) |
| Demoralizing Shout (Arms) | `20 + 0,25 × DCS + 0,05 × max HP` Physical по врагам в 500 |
| Shockwave (талант) | `15%` урона Bloodthirst волной |

Enraged Regeneration (пассив): атака 10% / входящий урон 6% → баф 4 с, +10% урона со всех источников, реген `0,75%` max HP. Ниже 40% HP эффекты сильнее на 50%.

## Таланты страницы

I0MD / I0MC — переключение страниц, в сим не входят. Остальные коды — в `TALENTS` модуля.

## Модель по карте (2026-12-18)

Прежняя Python-модель была приближённой; переписана по триггерам `war3map.j` (PreDamage_Heroes, PreDamage_Increase,
ArmorDamage_Increase, OnDamage_Heroes, Double_Time, Leap_A для Bloodthirst):

- **Enrage (A0LQ → B07F)**: атака воина (автоатака и удар Bloodthirst) с шансом 10% × Luck, с Titan's Grip 30% × Luck, вешает
  баф на 4 с (Berserker Rage: уровень 2, 6 с). Считается ожидаемой долей (expiry-buff, как Battlemask): урон игрока
  воина × (1 + 0,10), с Berserker Rage × (1 + 0,15); в Fury +10% крита и +15% скорости атаки. Баф ложится после
  атаки, которая его вызвала. Ниже 40% HP и 6% × Luck на входящем ударе — слой входящего урона (Part B).
- **Double Time**: на эффекте каждой способности 20% × Luck — кулдаун *предыдущей* нажатой способности заканчивается
  (ожидание: остаток × (1 − p)).
- **Типы урона**: автоатака и удар Bloodthirst — атаки без типа (бонусы физического типа к ним не идут);
  Whirlwind, Bloodthirst, Demoralizing Shout и Shockwave — Physical Type; Sulfuras — Magical Type; Fire Orb — без типа.
  Glass Cannon × 1,15 на весь урон.
- **Крит**: атаки ×(2 + рейтинг); физические заклинания критуют только с Demolish ×(1,40 + рейтинг);
  Sulfuras — только с Nightfall / Netherspike. Slaughterhouse: на крите + 15 + 2 AGI до умножения на крит.
- **Attack_Increase** атак: 1 + Relentless (25% × Luck × 0,80) + Titan's Grip (скорость атаки; кулдаун атаки при этом
  не сокращается).
- **Brutality**: DamageIncrease + 0,25 при цели ниже 40% (не отдельная казнь).
- **Пробивание**: предметы и Sunder Armor (или предмет I0NQ: +4 в Fury, +2 в остальных) — только на атаках; Sunder на
  Physical Type: +4 в Arms, +2 в остальных. Заклинания предметного пробивания не получают.
- **Отсечка Whirlwind**: (30 + 5 × ранг)% × Luck на каждой атаке воина, 40% (50% пока Whirlwind на кулдауне)
  итогового урона удара остальным манекенам, ENHANCED (своей брони не берёт).
- **Shockwave**: 0,15 урона Bloodthirst линией через цель — по всем манекенам (они стоят вместе).
- **Fire Orb**: `20 + 0,35 × STR + Potency` по каждому манекену с Glass Cannon, Enrage и пулом; эхо Sulfuras — ENHANCED.
- Battle Frenzy — проки скорости атаки (attack_procs), а не +10%; здоровье — с «+N Health» предметов (строкой);
  удача — со строк предметов.

## Входящий урон (Part B, 2026-12-18)

Все сборки идут прямым путём (манекены бьют воина). Enrage срабатывает 6% × Luck на любой полученный урон (не только
атаки), его урон ×1.5 ниже 40% здоровья, пока Enrage активен — реген 0.75% max HP/с. Bladestorm: −0.20 с с КД Whirlwind
за каждую атаку по воину. Berserker Rage: каждую секунду 80 магического урона по себе (пока ≥ 10% HP). Thirst for Battle:
+8% лайфстил и 5 + 2% max HP за атаку. Demoralizing Shout вешает B07G (5 с) для Voodoo. `-DINC_OFF=1` воспроизводит
модель Part A бит в бит.
