"""
All file paths and all fixed numbers live here.

Why one file: in the oral defence I need to point at a single place and say
"every number the project assumes is in config.py". Nothing is hidden in the
middle of the analysis code.
"""

import os

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
# The project root is the folder above this src/ folder.
ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR   = os.path.join(ROOT, "data")
OUT_TABLES = os.path.join(ROOT, "outputs", "tables")
OUT_CHARTS = os.path.join(ROOT, "outputs", "charts")

# data/ is split by what kind of thing the file is, so it is obvious at a
# glance which file is the field sheet, which is rain/weather, which is soil.
FIELD_DIR  = os.path.join(DATA_DIR, "field")       # what people measured in the field
WEATHER_DIR= os.path.join(DATA_DIR, "weather")     # rain, temperature, humidity
SOIL_DIR   = os.path.join(DATA_DIR, "soil")        # soil wetness and soil temperature
REF_DIR    = os.path.join(DATA_DIR, "reference")   # PDFs we only read, never compute from


def ensure_output_dirs():
    """Make the outputs folders if they are not there yet."""
    os.makedirs(OUT_TABLES, exist_ok=True)
    os.makedirs(OUT_CHARTS, exist_ok=True)


# ---------------------------------------------------------------------------
# Input files
# ---------------------------------------------------------------------------
# ---- The field QC sheet: the measurements ----
# Two versions exist. The loader reads .csv and .xlsx the same way, so you can
# point QC_FILE at either one and re-run; nothing else needs to change.
#
#   REAL : the full sheet the farm sent, 98 blocks with measurements
#   TEST : management's test copy, the same layout but only 4 blocks filled in
#
QC_FILE_REAL = os.path.join(FIELD_DIR, "QA_QC-Management_DNTY-UKMAC1.csv")
QC_FILE_TEST = os.path.join(FIELD_DIR, "QA_QC-Management.xlsx")

# Change this one line to switch between them.
QC_FILE = QC_FILE_REAL

# The QC guideline: the pass/fail bands the field team worked to (0-45 DAT only).
QC_GUIDE_FILE = os.path.join(FIELD_DIR, "Guidline QC tests.csv")

# NASA POWER HOURLY weather at the field's grid square (12.14 N, 104.08 E).
# One file holds every variable the brief asks for, all at hourly resolution:
#   T2M, T10M        air temperature at 2 m and 10 m   (two elevations)
#   RH2M, QV2M       air humidity: relative at 2 m, specific at 2 m
#   PRECTOTCORR      rainwater
#   TS               soil (earth skin) temperature
#   GWETTOP/ROOT/PROF  soil humidity at three depths
# Covers 4 Jul 2026 to 16 Dec 2026; real readings stop 13 Dec 2026.
WEATHER_FILE = os.path.join(
    WEATHER_DIR, "POWER_hourly_ALL_air_soil_rain_20260704_20261216_012d14N_104d08E_LST.csv")

# The soil values now arrive hourly inside WEATHER_FILE, so there is no longer a
# separate daily soil download. The old daily file is kept in data/soil/superseded.
SOIL_FILE = WEATHER_FILE

# Columns, grouped by what they measure. Named here so the rest of the code never
# hard-codes a NASA parameter name.
AIR_TEMP_COLS = ["T2M", "T10M"]        # two elevations
AIR_HUMID_COLS = ["RH2M", "QV2M"]      # relative (%) and specific (g/kg)
RAIN_COL = "PRECTOTCORR"
SOIL_TEMP_COL = "TS"
SOIL_WET_COLS = ["GWETTOP", "GWETROOT", "GWETPROF"]   # surface, root zone, profile

# The first download, from a DIFFERENT grid square (12.0 N, 104.0 E).
# Kept only to show in Step 2 that the grid square choice changes the answer.
WEATHER_FILE_OTHER_POINT = os.path.join(
    WEATHER_DIR, "POWER_hourly_OTHER_GRID_SQUARE_012d00N_104d00E_LST.csv")

# Sensor file that came with the course. Checked, has no location column,
# so it is NOT used as site data - mentioned as general reference only.
SOIL_SENSOR_FILE = os.path.join(SOIL_DIR, "soil_data_set.csv")


# ---------------------------------------------------------------------------
# The 10 growth stages, exactly as the field sheet names them
# ---------------------------------------------------------------------------
# stage number -> (short name, the DAT the sheet schedules it for)
# "DAT" = days after transplanting, so 0 DAT is planting day.
STAGES = {
    1:  ("Transplant",    0),
    2:  ("Establishment", 7),
    3:  ("Vegetative",    30),
    4:  ("Flowering",     45),
    5:  ("Fruit set",     60),
    6:  ("First harvest", 75),
    7:  ("Maturity",      None),   # sheet says "75 DAT+", no single fixed day
    8:  ("Harvest",       None),   # sheet says "75-150 DAT"
    9:  ("Plant health",  None),   # sheet says "75-150 DAT"
    10: ("End of cycle",  150),
}
# Stages 1-6 and 10 are the ones with a scheduled DAT we can compare against.
SCHEDULED_STAGES = {n: dat for n, (_, dat) in STAGES.items() if dat is not None}

CYCLE_END_DAT = 150   # from the sheet title "AGRONOMIC GROWTH STANDARD (0-150 DAT)"

# Stages 7, 8 and 9 are written in the sheet as WINDOWS ("75 DAT+", "75-150 DAT")
# rather than a single day, so they get a predicted date RANGE, not one date.
WINDOW_STAGES = [7, 8, 9]

# The sheet says stages 7-9 happen at 75 DAT or later. Rows recorded much
# earlier than that contradict the sheet's own definition, so they are flagged
# as suspect rather than quietly averaged in.
WINDOW_STAGE_MIN_DAT = 70

# How wide a window to calibrate: the middle 50 % of the recorded dates.
WINDOW_LOW_PCT, WINDOW_HIGH_PCT = 0.25, 0.75


# ---------------------------------------------------------------------------
# Growing degree days (GDD)
# ---------------------------------------------------------------------------
# Base temperature: the temperature below which the plant is treated as not
# growing. ASSUMPTION - a common value for pepper; it is not in any project file.
TBASE       = 10.0   # main case
TBASE_CHECK = 15.0   # second case, run to show how much the choice matters


# ---------------------------------------------------------------------------
# Flowering and fruit set (Step 4)
# ---------------------------------------------------------------------------
# Plants in one block do not all flower on the same day. We assume the spread
# of flowering dates is bell-shaped with this standard deviation, in days.
FLOWER_SPREAD_DAYS  = 5          # ASSUMPTION
FLOWER_SPREAD_CHECK = [3, 7]     # ASSUMPTION - smaller and larger, as a check
FRUIT_LAG_DAYS      = (7, 14)    # lecture slide: young fruits ~1-2 weeks after flowering


# ---------------------------------------------------------------------------
# Weather stress limits
# ---------------------------------------------------------------------------
# ASSUMPTIONS - none of the project files give these numbers.
HEAT_C          = 32.0   # an hour at or above 32 C counts as a heat-stress hour
HEAVY_RAIN_MM   = 7.6    # an hour with 7.6 mm or more counts as a heavy-rain hour
HEAVY_DAY_MM    = 20.0   # a day with 20 mm or more counts as a heavy-rain day
HUMID_RH        = 95.0   # an hour at or above 95 % humidity counts as a very-humid hour
HUMID_DAY_HOURS = 12     # a day with 12 or more very-humid hours is a very-humid day


# ---------------------------------------------------------------------------
# Yield (Step 5)
# ---------------------------------------------------------------------------
# Given in the brief: 1 block = 0.5 ha, 1 ha = 25,000 plants.
PLANTS_PER_BLOCK = 12500
# kg per plant, from the seed company planting guide. The field sheet has
# columns for measured yield but they are ALL EMPTY, so we must use the guide.
YIELD_KG_BASE  = 1.5     # lower figure in the guide
YIELD_KG_UPPER = 1.6     # upper figure in the guide
N_HARVESTS     = 5       # the sheet has columns for 5 harvests

# Yield loss from weather. ASSUMPTIONS - no project file gives these.
LOSS_PER_HEAT_DAY       = 0.5    # % of yield lost per heat day in the sensitive window
LOSS_PER_HEAVY_RAIN_DAY = 0.5    # % per heavy-rain day in the sensitive window
LOSS_PER_HUMID_DAY      = 0.25   # % per very-humid day in the sensitive window
LOSS_CAP                = 30.0   # % - the weather loss is never allowed above this
# The window we treat as sensitive: flowering and fruit set, in DAT.
SENSITIVE_DAT = (40, 75)
