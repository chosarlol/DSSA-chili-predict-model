# Chili growth stages, weather stress and yield — Red Sky 86 F1

Final project for DSSA (Data Science for Smart Agriculture), Year 3 Semester 1.

## The question

Can we predict when a chili block reaches each growth stage from weather alone? And can we
say anything useful about rainfall, weather stress and harvest yield?

**Short answer, stated up front:** on this dataset, growing degree days (GDD) add **no**
predictive value over simply counting days. That is the project's main finding, and the
notebook demonstrates it rather than hiding it. Two reasons:

1. The stage dates in the field sheet are a **fixed inspection schedule** (0, 7, 30, 45,
   60, 75 DAT), not dates anybody observed the plants reach. There is no real event to
   predict.
2. In this tropical season heat accumulates at a nearly constant 17.7 GDD/day, so
   "enough heat collected" and "enough days passed" are almost the same statement.

The one piece of genuine timing information comes from the plant counts, not the weather:
the flower counts put half-flowering at about **41 DAT**, a few days earlier than the
scheduled 45 DAT visit.

## How this meets the brief

| What the brief asks for | Where it is |
|---|---|
| Hourly air temperature **at different elevations** | `T2M` (2 m) and `T10M` (10 m) — notebook `03` §3 |
| Hourly air humidity | `RH2M` (relative), `QV2M` (specific) — notebook `03` §3 |
| Hourly rainwater | `PRECTOTCORR` — notebook `03` |
| Hourly **soil temperature** | `TS` — notebook `03` §6 |
| Hourly **soil humidity** | `GWETTOP`, `GWETROOT`, `GWETPROF` — notebook `03` §6 |
| From 0 DAT to end of harvesting | 4 Jul – 13 Dec 2026 (see *Limits* — the last blocks finish Mar 2027, which has not happened) |
| Calculate GDD | notebook `04`, per block from its own planting date |
| Prediction model for the date of **each of the 10 stages** | notebook `05` — stages 1–6 and 10 as single dates, 7–9 as windows |
| **Combined with the weather data** | notebook `05` §5 — seven rival weather clocks, compared |
| Yield loss due to the weather | notebook `06` §3 |
| Daily yield, 1st harvest → end of season | notebook `06` §4, `daily_yield.csv` |
| 1 block = 0.5 ha, 1 ha = 25,000 plants | `src/config.py` |
| Use the file's data to build the model | per-category tables, notebook `02` §4 |
| Do not train the data in AI | simple GDD thresholds throughout — no machine learning anywhere |

One clause cannot be fully met: POWER publishes **relative humidity only at 2 m**, so there
is no 10 m humidity to download. Specific humidity (`QV2M`) is supplied as a second humidity
measure instead, and notebook `03` says so.

## Repository layout

```
project-final/
├── notebooks/                  six topic notebooks, each runs on its own
│   ├── 01_data_cleaning.ipynb      the 3-row header, dates, missing values
│   ├── 02_data_mapping.ipynb       block / survey / per-category tables
│   ├── 03_weather.ipynb            hourly -> daily, stress hours, soil
│   ├── 04_gdd.ipynb                growing degree days per block
│   ├── 05_prediction.ipynb         the model, and the honest test of it
│   └── 06_yield_and_summary.ipynb  stress, yield, findings, limits
├── chili_growth_stages.ipynb   the same analysis as one combined report
├── src/                        the actual code, one file per job
│   ├── config.py               every file path and every fixed number
│   ├── clean_field.py          load/clean the field sheet, split into categories
│   ├── weather_gdd.py          clean weather, daily table, growing degree days
│   ├── model_predict.py        stage-date model + the honest test of it
│   ├── yield_loss.py           stress days + the assumed loss rule
│   ├── yield_model.py          plants and loss -> kilograms
│   ├── plots.py                every chart
│   └── pipeline.py             runs the steps in order
├── data/                       inputs, grouped by what kind of thing they are
│   ├── field/                  what people measured in the field
│   ├── weather/                rain, temperature, humidity
│   ├── soil/                   soil wetness and soil temperature
│   └── reference/              PDFs we read but never compute from
└── outputs/
    ├── tables/                 32 result tables (CSV)
    └── charts/                 13 charts (PNG)
```

`data/` is **not** committed — it holds the farm's plant-level records. See *Data* below.

## Data

### `data/field/` — what people measured

| File | What it is |
|---|---|
| `QA_QC-Management_DNTY-UKMAC1.csv` | **The main input.** 98 blocks planted 4 Jul – 17 Oct 2026, with per-plant measurements for stages 3–6 |
| `Guidline QC tests.csv` | The pass/fail bands the field team worked to (0–45 DAT only) |
| `DATA_COLLECTION_FORM_…csv` | The blank collection form — bands only, no observations |
| `superseded/QA_QC-Management.csv` | The earlier version of the sheet, with only 4 blocks filled in. Kept for reference, not used |

### `data/weather/` — rain, temperature, humidity

| File | What it is |
|---|---|
| `POWER_hourly_ALL_air_soil_rain_20260704_20261216_012d14N_104d08E_LST.csv` | **The one used.** Every variable the brief asks for, all hourly: `T2M`, `T10M`, `RH2M`, `QV2M`, `PRECTOTCORR`, `TS`, `GWETTOP`, `GWETROOT`, `GWETPROF`. Real readings to 13 Dec 2026 |
| `POWER_hourly_OTHER_GRID_SQUARE_012d00N_104d00E_LST.csv` | A *different* grid square (12.0 N, 104.0 E). Kept only as a warning — see below |
| `superseded/` | The earlier, shorter download for the same square |

### `data/soil/` — soil wetness and temperature

| File | What it is |
|---|---|
Soil now arrives **hourly inside the weather file**, so there is no separate daily soil download any more.

| `soil_data_set.csv` | Course sensor file. Checked: it has no latitude, longitude or region column, so there is no way to show it describes this farm. **Not used as site data** |
| `superseded/` | The earlier, shorter download |

### `data/reference/` — read, never computed from

`DSSA.pdf` (soil lab report for the site), `PLANTING GUIDE … RED SKY 86.pdf` (where the
1.5–1.6 kg/plant figure comes from), and three lecture PDFs.

`DSS301_Week6_Synthetic_Chili_72_Block_Slides.pdf` belongs to a **different** assignment.
Its own slides say *"Never mix this file with the earlier confidential-derived sample"*,
so its yield figures are **not** used here even though they would fill our missing yield.

### The grid square matters

NASA POWER reports values for a grid square of roughly 0.5 × 0.625°, not for a point. The
farm (12.14 N, 104.08 E) falls in a **different** square from the first download
(12.0 N, 104.0 E) — about 18 km away and 275 m higher. The two squares tell opposite
stories about this season, so only the farm's own square is used.

### Getting the NASA POWER files again

The notebook's files were fetched from the POWER API:

```
https://power.larc.nasa.gov/api/temporal/hourly/point
  ?parameters=T2M,T10M,RH2M,QV2M,PRECTOTCORR,TS,GWETTOP,GWETROOT,GWETPROF
  &community=AG&longitude=104.08&latitude=12.14
  &start=20260704&end=20261216&format=csv&time-standard=LST

All nine variables, soil included, are available at hourly resolution.
```

If you use the web download form instead, note it takes dates as **month/day/year**.

## Running it

Needs Python with `pandas`, `numpy`, `matplotlib`, `jupyter`.

```bash
# the whole analysis, printing every check and saving every table and chart
python -m src.pipeline

# the same, but against management's 4-block test sheet; results go to
# outputs/tables/test and outputs/charts/test so real results are not overwritten
python -m src.pipeline test

# or open any notebook - each runs on its own
jupyter notebook notebooks/05_prediction.ipynb
```

Which field sheet is live is one line in `src/config.py`:

```python
QC_FILE_REAL = .../QA_QC-Management_DNTY-UKMAC1.csv   # 98 blocks measured
QC_FILE_TEST = .../QA_QC-Management.xlsx              # 4 blocks measured (test)
QC_FILE = QC_FILE_REAL
```

The loader reads `.csv` and `.xlsx` the same way, so either format works.

## Notebooks

There are two ways to read the same analysis.

**Six topic notebooks** in `notebooks/` — one subject each, so a single question can be
opened and defended without scrolling past everything else:

| Notebook | What it covers |
|---|---|
| `01_data_cleaning` | Why the sheet needs cleaning: the three-row header, day-first dates, what the blanks mean |
| `02_data_mapping` | Wide sheet → block table, survey table, per-category tables. **Shows the stage dates are a schedule** |
| `03_weather` | Hourly → daily, the `-999` problem, counting stress hours, soil |
| `04_gdd` | Growing degree days per block; the test that GDD is near-linear in days |
| `05_prediction` | Thresholds, leave-one-block-out, **the schedule-baseline comparison**, flowering onset |
| `06_yield_and_summary` | Stress days, the assumed loss rule, yield, findings and limits |

**Each one is independent.** Every notebook rebuilds what it needs from `src/` — about two
seconds — so they can be run in any order, or alone. They also find the project folder
themselves, so it does not matter where Jupyter was started.

`chili_growth_stages.ipynb` in the root is the same analysis as one combined report, kept
for reading end to end.

## Key results

| | |
|---|---|
| Blocks analysed | 98, planted 4 Jul – 17 Oct 2026 |
| Weather covered | 163 days, 4 Jul – 13 Dec 2026 |
| Temperature | highs 27.6–35.4 °C, lows 22.1–25.4 °C |
| Rain / humidity | 857 mm total, 82.9 % mean RH |
| Stress days | 55 heat days (216 hours), 6 heavy-rain, 5 very-humid |
| Heat accumulation | 17.7 GDD/day at base 10 °C |
| Stage thresholds (base 10) | 0 / 125 / 536 / 797 / 1061 / 1322 GDD |
| GDD model error (leave-one-out) | 0.50–0.72 days for stages 2–6 |
| **Schedule baseline error** | **0.00 days — the GDD model does not beat it** |
| **Best of seven weather clocks** | **`days`, which uses no weather at all: 0.08 d vs 0.53 d for the best weather clock** |
| Air temp 2 m vs 10 m | correlate at r = 0.99; swapping them moves the error by 0.02 days |
| Stages 7–9 (windows) | 1311–1355 GDD, ≈74–76 DAT; ~50 % of recorded dates land inside |
| Half-flowering (from flower counts) | ~41 DAT, vs 45 DAT scheduled |
| Potential yield | 1,838–1,960 t (1,225,000 plants × 1.5–1.6 kg, = 37.5 t/ha) |
| Projected after assumed loss (mean 4.4 %) | 1,756–1,873 t |
| **Actually harvested by 13 Dec** | **1,122 t (64 %) — the rest is forecast past the data** |
| Blocks that completed their 150-day cycle | 18 of 98 (18 %) |

## Assumptions

Every one of these lives in `src/config.py`.

| Assumption | Value | Why |
|---|---|---|
| Base temperature | 10 °C (15 °C checked) | Common figure for pepper; not in any project file |
| Heat-stress hour | ≥ 32 °C | Our proposal — no source gave one |
| Heavy-rain hour / day | ≥ 7.6 mm/h, ≥ 20 mm/day | Our proposal |
| Very-humid hour / day | ≥ 95 % RH, ≥ 12 such hours | Our proposal |
| Flowering spread | 5 days (3 and 7 checked) | Needed to read half-flowering off the share flowering |
| Sensitive window | 40–75 DAT | Flowering and fruit set are when stress costs fruit |
| Loss per stress day | 0.5 % heat, 0.5 % rain, 0.25 % humid, capped 30 % | **Invented.** Run at ×0.5 and ×2 to show it dominates the answer |
| kg per plant | 1.5 / 1.6 | Seed company guide — **not** this farm |
| Harvests | 5, evenly spread, 14 days apart | Sheet has the columns but no weights |
| Plants per block | 12,500 | Given: 0.5 ha × 25,000 plants/ha |

## Limits

1. **The stage dates are a schedule, not observations.** The biggest limit on the project;
   no modelling can get around it.
2. **No yield was ever recorded.** The sheet's weight columns exist and are entirely empty,
   so the whole yield section illustrates a method rather than reporting a harvest.
3. **The loss rule is invented.** Doubling the rate doubles the loss.
4. **Weather is a grid square, not the farm.**
5. **One season, one place.** The "GDD adds nothing" finding depends on steady tropical
   heat and would not hold in a temperate season.
6. **Weather stops 13 Dec 2026.** The brief asks for weather "until the end of harvesting",
   but the last blocks were planted 17 Oct, so their 150 DAT falls on **16 Mar 2027** —
   93 days past the data. Those days have not happened yet. This is also why 36 % of the
   projected tonnage is forecast rather than harvest.
7. **`projected_kg` is not a harvest.** It assumes every block completes a full cycle; only
   18 % had. `harvested_to_date.csv` gives the part with weather behind it.

## Using a different data file

Change the path in `src/config.py` and re-run. The loader handles the sheet's three-row
header generically, so a sheet with the same layout but more blocks will work unchanged.
Fixed numbers are all in the same file.

## Chart colours

The charts use the Okabe–Ito colour-blind-safe palette. Every pair of colours was checked
for separation under simulated red-blind, green-blind and blue-blind vision; all pairs
pass. The earlier palette had two pairs (green/grey and orange/yellow) that collapsed into
each other, so it was replaced.

## What would improve the work most

1. **Record the date each stage was actually observed**, instead of visiting on a fixed
   schedule. Everything else depends on this.
2. **Fill in the harvest weight columns** that already exist in the sheet.
3. **Put a logger in the field**, replacing a 0.5° grid square with the farm's own weather.

With those three, the loss model could be *fitted* rather than invented — 98 blocks with
staggered planting dates is a genuinely good design for it, and the data layout is already
right.

## References

- NASA POWER (MERRA-2), https://power.larc.nasa.gov/
- Seed company planting guide, *Red Sky 86 F1* (in `data/reference/`)
- Course lecture material on crop systems, growth stages and precision agriculture
- Okabe & Ito, *Color Universal Design* (chart palette)
