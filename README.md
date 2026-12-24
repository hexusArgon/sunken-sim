# Sunken City sims

Точный расчёт урона героев карты Sunken City v2.5.2c: 21 класс, 59 специализаций. Бои считает видеокарта (OpenCL, float64). Карта лежит в `maps/`.

## Приложение

Ярлык «Sunken City sims» на рабочем столе. Первый раз его ставит `setup_app.cmd`: двойной клик в папке репозитория.

- Главная: лучшие сборки последних прогонов, урон по источникам.
- Новый прогон: специализации, число и вид целей, сколько предметов, свои предметы сверх топа, запреты. Внизу — сколько это займёт на этом компьютере.
- Прогоны: очередь, пауза, продолжение, журнал.

Подробности — `docs/app.md`.

## Командная строка

Python 3.11 и `pip install -r requirements.txt`.

```
python tools/run_opencl.py --hero priest --spec shadow --top 150
```

Все параметры и проверка видеокарты — `docs/opencl.md`. Модель боя — `docs/defense-model.md` и `docs/<класс>.md`, правила поиска — `docs/guide.md` и `farm/SEARCH_SAFETY.md`.

## Проверки

```
python -m pytest -q farm app
```

## Карты

`maps/` — карта, с которой считают симы, и её варианты All Pick. Как их собирают: `docs/hero-all-pick-v2.md`, `docs/hero-crystal-pick.md`.
