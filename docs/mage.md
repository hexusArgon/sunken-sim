# Маг

> 2026-12-23: правки по карте для всех классов (автоатаки без типа урона, Aruzal, предметы на атаках, предметы призванных, очки Escape) — `docs/defense-model.md`, раздел «Map audit of every GPU class». Таблицы сборок ниже посчитаны до этих правок.

Общие правила боя, предметов, кулдаунов и бафов — в `docs/guide.md`. Здесь маг, уровень 15, 30 секунд, ожидаемый урон.

С 2026-12-04 маг считается только точным OpenCL-ядром `farm/hybrid/mage_cl.py` (Python-модель `sunken_sim/mage.py`, гибрид DirectML и Fire-брокер удалены). Эталоны — `farm/hybrid/fixtures/mage.json` (2760 боёв Python == GPU + 18 доводок), отчёт для HTML — режим report ядра (`tools/mage_html_enrich.py`), одиночная таблица — `python3.11 extract/one_slot_classes.py mage`.

Предыдущий поиск остановлен: формулы Ring of Frost, Greater Pyroblast и Iceflow Mantle были неверные, сид талантов был один на все спеки, и бой не держал длительность Evocation и Cold Splinters. Старые JSON и канвас Mage sims удалены.

Входящий урон и хил — по общему гайду. Лечение Arcane Pulse, руны и лечение Evocation в DPS не входят. Снижение входящего урона не входит. Runemastery игнорируется: в перебор талантов не входит.

Маг кастер: топ урона всегда от способностей. Эти вещи в пул не входят: Serathil, Ardite Impaler, Stormforged Axe, Cinderblade, Killmaim, Zandalari Kris, Butterfly, Tuskarr Shank, Windcutter, Band of Flame, General's Warhelm, Warlord's Battlemask, Edge of the Red Court, Blackrock Hammer.

## Лист

Юнит O00G. На 6 уровне: 15 силы, 12 ловкости, 48 интеллекта. Белый удар `11 + 0,75 × интеллект`. Мана `175 + 7 × интеллект`. Базовый взмах 2 с.

В Fire пассив Hydra забирает скорость атаки у взмаха мага и отдаёт гидрам 75% этого стата. У Frost и Arcane этой пассивки нет: взмах мага считается как обычно, а гидры от таланта Lava Spawn бьют с интервалом 1,55 с (v2.5.2b: o00D ua1c 1,4 → 1,55).

Archmage умножает коэффициенты интеллекта умений и талантов мага на 1,35. На силу атаки и на интеллект с вещей это не распространяется. Pyromaniac: `+3 Potency + 5% интеллекта × Archmage`.

## Панель по специализациям

Смена спека крутит уровень способности A00D. Общие кнопки не снимаются.

| Кнопка | Frost | Arcane | Fire |
|---|---|---|---|
| Living Bomb, Q | да | да | да |
| Ring of Frost, W | да | да | да |
| Arcane Blast, E | да | да | да |
| Arcane Pulse, D, лечение | да | да | да |
| Blizzard, F | да | снимается | снимается |
| Evocation, F | снимается | да | снимается |
| Hydra, F | снимается | снимается | да |

При входе в Arcane снимается Blizzard и надевается Evocation, Cinderflame обнуляется. При входе в Fire снимается Evocation и надевается Hydra, обнуляются Cinderflame и стаки Arcane Blast. При входе в Frost снимается Hydra и надевается Blizzard, Cinderflame обнуляется.

Lava Spawn — талант, не кнопка. В триггере призыва нет проверки специализации: при взятом таланте Frost и Arcane тоже призывают гидр. Кнопки Hydra и пассивки «скорость атаки уходит гидрам» у них нет.

Приоритет каста: Living Bomb, если дот спадёт в ближайшую секунду. Затем кнопка F этого спека, если она есть и её можно жать. Затем Arcane Blast, затем Ring of Frost. Evocation жмётся, когда урон уже нечем оплатить. Это бафф на 3 с, не оглушение: маг в эти секунды атакует и кастует.

Базы кулдаунов, ранг 1: Living Bomb 8 с и 30 маны, Arcane Blast 8 с и 30 маны, Ring of Frost 13 с и 40 маны, Blizzard 13 с и 40 маны, Hydra 13 с и 40 маны, Evocation 13 с и 0 маны. Amplification снимает ещё 2 с только с Arcane Blast. Felo'melorn снимает ещё 3 с только с Hydra.

## Мастерство спека

| Спек | Эффект |
|---|---|
| Frost | Сильнее снижение урона Frost Spell Mastery. В исходящий урон не входит. Chill снимает 0,2 с с Arcane Pulse; эта кнопка в симе не жмётся |
| Arcane | +5% и +0,2% за Mastery к шансу сброса кулдауна. В шанс входят Mastery с вещей, пять очков и текущие стаки Cold Splinters |
| Fire | Pyroblast × `(1 + 0,0075 × Mastery)`. В Mastery входят вещи, очки и стаки Cold Splinters на момент выстрела |

## Урон умений

Ранг 1. `A` — множитель Archmage, 1 или 1,35.

Три формулы ниже взяты как исправление триггера.

| Умение | База до Potency и типа |
|---|---|
| Living Bomb, тик | `10 + 0,12 × интеллект × A`. Период 0,75 с, держится 8 с. Blazing Soul делит период на `1,15 + 0,50 × Potency / 100` и поднимает шанс взрыва с 15% до 30%. Firelord's Hood делит период ещё на 1,25. Potency здесь включает пять очков |
| Взрыв тика | `10 + 0,12 × интеллект`, без Archmage, по всем целям в 200 |
| Fire Bomb | При обновлении уже висящей бомбы: `(40 + интеллект × A)`. С Firestarter ×1,25. По всем целям |
| Blizzard | `(5 + 0,50 × интеллект × A) × 1,20` с Ice Shards. Волн: округление `5 × (1 + спешка)`. Интервал `1 / (1 + спешка)`, с Iceflow Mantle этот интервал ×0,8. Число волн мантия не меняет. Одна метель. Chill на 3 с |
| Ring of Frost | Через 1,65 с: `(60 + 1,8 × интеллект × A) × 1,15` с Iceflow Gloves. По всем целям. Уже охлаждённая цель получает Freeze на 2 с, с перчатками на 3 с |
| Arcane Blast | `(80 + 2,50 × интеллект × A) × 1,20 ^ стаки`. Стаки растут после удара и в бою не спадают. Frost вешает Brain Freeze, урон удара тот же. Arcane копит стаки, потолок 3, с Arcane Surge 8. Fire делит удар на 4, Potency прибавляется к каждому. Girdle of the Elemental Triad включает все три эффекта сразу |
| Supernova | `50 + 3,00 × интеллект × A` по всем целям. Выше 90% здоровья цели — всегда, иначе ожидание 10% |
| Ice Lance | С каждого каста, если талант взят: `20 + 0,50 × интеллект × A` в одну цель. Chill 4 с |
| Frostfire Bolt | С Arcane Blast: `20 + 0,90 × интеллект × A + 50`. Chill и Living Bomb дают ×1,25 каждый. С Chill 15% этого урона по остальным целям. Оба дебаффа снимаются, через 0,5 с второй болт уже без этих множителей |
| Pyroblast | `(10 + доля × интеллект × A) × Cinderflame` по каждой цели. В триггере ветки переставлены: без Greater Pyroblast доля 0,10, порог 30, удар не магический. С талантом доля 0,08, порог 50, удар магический. Удар всегда Disease и Cinderflame с него не копится. В Fire сверху множитель мастерства |
| Hydra | Кнопка есть только в Fire: три гидры, 10 с, с Burning Fury 14 с. Удар `5 + целая часть(0,40 × интеллект × A)`. Интервал в Fire `1,55 / (1 + 0,75 × скорость атаки)`, у гидр Lava Spawn вне Fire интервал 1,55 с (в v2.5.2a было 1,4). Потолок 10 |

Клив гидры — 20% нанесённого урона (ENHANCED: своей брони не берёт) по каждой другой цели в 200. Burning Fury добавляет те же 20% к цели, по которой пришёлся удар. На пяти целях сумма клива по четырём соседним равна 80% одного удара, не второму полному удару.

Cinderflame копится в Fire, с талантом Overpowered или с Shoulderpads of the Elemental Triad. Шанс 20% (v2.5.2b, было 25%), посох Кирин-Тора даёт ещё 5%, Luck умножает шанс, включая пять очков. Выстрел Pyroblast требует Fire или Overpowered. Порог и тип — у Greater Pyroblast. Ресурс в бою не спадает и обнуляется при смене спека.

Evocation есть только в Arcane. Пассив на каждый магический удар: `+8% + текущая мана / 7500`. Актив — бафф на 3 с: раз в секунду возвращает 10% недостающей маны. Героя он не занимает.

Frostbite: Chill ×1,08, Freeze ×1,12, пока висит дебафф. Длительность Chill и Freeze считается по часам. Cold Splinters: +2 Mastery за Chill и +4 за Freeze, потолок 30, стаки растут от события к событию и держатся до конца окна.

Цели стоят в одной точке, удар по площади задевает всех.

## Почему прошлый поиск уходил в автоатаку

Сид талантов был один: Archmage, Ice Lance, Frostfire Bolt. Набор вещей шёл под него. На Arcane в четыре цели этот набор заходил в скорость атаки и крит. Потом таланты и глифы перебирались вместе уже на одной шестёрке и оставались в этой связке.

Проверка тех же боёв: кастерская связка на лавочных вещах давала 2743 DPS, автоатаковая — 1782. Формула удара автоатаку над кастером не ставила. Ошибался порядок поиска.

Сид вещей теперь свой у спека и держит глифы, пока таланты ещё не выбраны: Frost — Archmage, Frostfire Bolt, Freezeburn; Arcane — Archmage, Arcane Surge, Amplification; Fire — Archmage, Burning Fury, Pyromaniac. Дальше порядок из общего гайда: восемь шестёрок, на каждой своя ротация всех троек талантов, кроме Runemastery, глифы после.

## Классовые вещи

| Вещь | Что входит в урон |
|---|---|
| Firelord's Hood | Тик Living Bomb чаще на 25% |
| Felo'melorn | −3 с к базе Hydra |
| Iceflow Gloves | Ring of Frost ×1,15, Freeze 3 с вместо 2 с |
| Iceflow Mantle | Интервал волн Blizzard ×0,8 |
| Mantle of the Kirin'tor | Прок Arcane Spell Mastery сбрасывает Arcane Blast |
| Staff of the Kirin'tor | +5% к шансу Cinderflame и к шансу сброса кулдауна |
| Girdle of the Elemental Triad | Arcane Blast получает эффекты Frost, Arcane и Fire сразу |
| Shoulderpads of the Elemental Triad | Cinderflame копится и вне Fire. Выстрел Pyroblast по-прежнему требует Fire или Overpowered |

## Глифы и бафы

Глифы общие с жрецом. До урона доходят Unsealed Power, Glass Cannon, Animosity, Fortitude, Supremacy, Mindhaste, Thunder, Hellfire, Blood Violence. Battle Frenzy и Silent Messenger считаются вероятностью по времени, как в `docs/guide.md` (с 2026-11-12: с удачей; Silent Messenger продлевается каждым критом).

Заклинания критуют с Nightfall (×1,65) или Netherspike (×1,50). Pyroblast без Greater Pyroblast не критует.

## Входящий урон и прямой путь (Part B, 2026-12-07)

Сборка идёт прямым путём (каждое событие по каждой цели со своей бронёй и пулом), если на ней есть вещь входящего
слоя, предмет пула или Voodoo, пробивание брони, Fire Orb I07O, Sulfuras I0BR, Voidseeker I07Y, Iron Cleaver I055
или глифы Blood Violence I0H6 / Hellfire I0H3. Остальные сборки считаются прежней формулой и совпадают бит в бит
(в тесте с `INC_OFF` все 2760 боёв фикстур без изменений).

На прямом пути, как на карте:
- пробивание брони только у автоатак (I0NT, I0QN); у заклинаний его нет;
- всплеск Fire Orb: 20 + 0,35 INT + Potency на каждую цель, Glass Cannon и пул, без пробивания;
- Sulfuras: (INT + Potency) магическим типом, с крит. уроном заклинаний, Voidseeker и пулом; Hellfire без пробивания;
- эхо (ENHANCED) без Potency, пула и Mallet; гидры — призванные (Mallet ×0,5; Potency, Pet Damage, предметы призванных — docs/defense-model.md, 2026-12-23);
- Progenitor Mallet ×0,5 на весь урон мага: заклинания магические, нетипового урона у мага почти нет;
- входящий слой целиком: удары манекенов, здоровье, лечение (модельное лечение 75% HP каждые 3 с — своё, маг
  с Intelligence), Bloodlord's Regalia, отражение, Shado-Pan, Saberclaws, Apocalypse, процы по урону (Blood Violence,
  Sigil, Raven, Swarm, Coldspine, Hourglass на Living Bomb (Q), Scourgelord, Hanged, Deathblade);
- Dinokeeper's Warmace и Shugi's Swimsuit через гидры: автоатака мага при живой гидре, гидра бьёт на 1,6 × DCS;
  Swimsuit — 75 с атаки гидры. Крит (Beastfury, Mark of the Wild) и Pet Damage у них такие же, как у гидр.

Что изменилось в фикстурах: 1626 из 2760 боёв (вещи входящего слоя и правки карты), отношение от ×0,50 (Mallet)
до ×2,37 (Bloodlord's Regalia копит всё своё лечение мага). Лучшие Arcane-сборки с Sulfuras и I0NT теряют около 14%:
пробивание больше не идёт в заклинания, а удар Sulfuras считается по карте.

## Что сим не делает

Полёт Pyroblast. Переключение Elemental Orb посреди боя. Руны. Пять очков навыков симятся один раз, на сборке с лучшим DPS, как в общем гайде.
