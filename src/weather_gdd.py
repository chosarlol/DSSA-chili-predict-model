"""
Step 2 and Step 3: the weather side.

Two jobs:
  1. Turn NASA's hourly file into a clean daily weather table, and count the
     stress hours while we still have the hourly detail.
  2. Turn that daily table into growing degree days (GDD), and add up GDD from
     each block's own planting day.

GDD in one sentence: the plant is treated as collecting a little heat every
day, and a stage happens once it has collected enough. A day contributes
(day's mean temperature - base temperature), and never less than zero.
"""

import numpy as np
import pandas as pd

from . import config
from .clean_field import check


# ---------------------------------------------------------------------------
# hourly weather
# ---------------------------------------------------------------------------
def load_hourly(path=None):
    """Read a NASA POWER hourly file into a table with a real datetime column.

    The file starts with a block of explanation lines, then a line that says
    '-END HEADER-', and only then the column names. So we find that line first
    and tell pandas to start reading after it.
    """
    path = path or config.WEATHER_FILE
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    header_end = next(i for i, L in enumerate(lines) if "-END HEADER-" in L)

    df = pd.read_csv(path, skiprows=header_end + 1)
    df["datetime"] = pd.to_datetime(dict(year=df.YEAR, month=df.MO, day=df.DY, hour=df.HR))
    return df


def clean_hourly(df):
    """Replace NASA's missing-value code and drop readings that cannot be real.

    NASA writes -999 where it has no value, which would wreck every average, so
    that becomes 'missing'. Then anything outside a sensible physical range is
    also treated as missing.
    """
    out = df.copy()
    out = out.replace(-999, np.nan)

    # Sensible physical range for every variable the brief asks for.
    limits = {"T2M": (0, 50),         # air temperature at 2 m, C
              "T10M": (0, 50),        # air temperature at 10 m, C
              "RH2M": (0, 100),       # relative humidity at 2 m, %
              "QV2M": (0, 50),        # specific humidity at 2 m, g/kg
              "PRECTOTCORR": (0, 100),  # rain, mm per hour
              "TS": (0, 70),          # soil (earth skin) temperature, C
              "GWETTOP": (0, 1),      # soil wetness, share
              "GWETROOT": (0, 1),
              "GWETPROF": (0, 1)}
    for col, (lo, hi) in limits.items():
        if col in out.columns:
            bad = (out[col] < lo) | (out[col] > hi)
            out.loc[bad, col] = np.nan

    # Rows where the temperature is missing are hours NASA has not published
    # yet (the end of the file). Drop them so they do not create empty days.
    out = out.dropna(subset=["T2M"]).reset_index(drop=True)
    return out


def daily_table(hourly):
    """Collapse the hourly table to one row per day.

    We keep the hourly file long enough to count stress HOURS, because a day
    that touches 33 C for one hour is not the same as a day that sits at 33 C
    for eight hours, and a daily average would hide that completely.
    """
    h = hourly.copy()
    h["date"] = h["datetime"].dt.normalize()

    agg = {
        "Tmax": ("T2M", "max"),
        "Tmin": ("T2M", "min"),
        "Tmean": ("T2M", "mean"),
        "RHmean": ("RH2M", "mean"),
        "rain_mm": ("PRECTOTCORR", "sum"),
        "hours": ("T2M", "size"),
    }
    # Air temperature at the second elevation (10 m), if the file has it.
    if "T10M" in h.columns:
        agg.update({"Tmax_10m": ("T10M", "max"), "Tmin_10m": ("T10M", "min"),
                    "Tmean_10m": ("T10M", "mean")})
    # Specific humidity - a second humidity measure that, unlike relative
    # humidity, does not move just because the temperature moved.
    if "QV2M" in h.columns:
        agg["QVmean"] = ("QV2M", "mean")
    # Soil temperature and soil wetness, now available hour by hour.
    if "TS" in h.columns:
        agg.update({"soilT_max": ("TS", "max"), "soilT_min": ("TS", "min"),
                    "soilT_mean": ("TS", "mean")})
    for col, name in [("GWETTOP", "soil_wet_top"), ("GWETROOT", "soil_wet_root"),
                      ("GWETPROF", "soil_wet_prof")]:
        if col in h.columns:
            agg[name] = (col, "mean")

    daily = h.groupby("date").agg(**agg).reset_index()

    # Tmid is the usual GDD mean: halfway between the day's high and low.
    # We use Tmid (not the average of all 24 readings) because that is what the
    # lecture example uses, so our numbers can be compared with it.
    daily["Tmid"] = (daily["Tmax"] + daily["Tmin"]) / 2

    # stress hours, counted from the hourly data
    heat  = h[h["T2M"] >= config.HEAT_C].groupby("date").size()
    rainh = h[h["PRECTOTCORR"] >= config.HEAVY_RAIN_MM].groupby("date").size()
    humid = h[h["RH2M"] >= config.HUMID_RH].groupby("date").size()
    daily["heat_hours"]       = daily["date"].map(heat).fillna(0).astype(int)
    daily["heavy_rain_hours"] = daily["date"].map(rainh).fillna(0).astype(int)
    daily["humid_hours"]      = daily["date"].map(humid).fillna(0).astype(int)

    # whole-day stress flags
    daily["heat_day"]       = daily["heat_hours"] > 0
    daily["heavy_rain_day"] = daily["rain_mm"] >= config.HEAVY_DAY_MM
    daily["humid_day"]      = daily["humid_hours"] >= config.HUMID_DAY_HOURS

    # keep only complete days, so a half-published last day cannot skew things
    daily = daily[daily["hours"] == 24].reset_index(drop=True)

    for c in daily.columns:
        if c not in ("date", "hours") and daily[c].dtype.kind == "f":
            daily[c] = daily[c].round(3)
    return daily


def add_gdd(daily, tbase=None, tbase_check=None):
    """Add the daily growing-degree-day columns.

    GDD for one day = day's mean temperature - base temperature, and never
    below zero (a cold day does not take growth away, it just adds nothing).
    """
    tbase = config.TBASE if tbase is None else tbase
    tbase_check = config.TBASE_CHECK if tbase_check is None else tbase_check

    out = daily.copy()
    out["gdd%d" % int(tbase)] = (out["Tmid"] - tbase).clip(lower=0).round(2)
    out["gdd%d" % int(tbase_check)] = (out["Tmid"] - tbase_check).clip(lower=0).round(2)
    return out


def add_weather_clocks(daily, tbase=None):
    """Build several rival "clocks" the crop could be running on.

    The brief asks for the stage prediction to be combined with the weather we
    downloaded - not temperature alone. Each column below is a different way of
    turning a day's weather into "how much progress the crop made today". We can
    then ask which one predicts the recorded stage dates best.

      days          one unit per day - the no-weather baseline
      gdd10         the standard growing degree day, air temperature at 2 m
      gdd10_10m     the same, but using air temperature at 10 m
      gdd_soil      degree days from SOIL temperature instead of air
      gdd_dry       heat only counts on days that were not waterlogged
      gdd_nonstress heat only counts on days that were not heat-stressed
      gdd_humid_adj heat is reduced on very humid days

    The last three are ASSUMPTIONS about how stress slows a plant down. They are
    here to be tested, not believed.
    """
    tbase = config.TBASE if tbase is None else tbase
    out = daily.copy()

    # the no-weather baseline: every day counts exactly the same
    out["days"] = 1.0

    if "Tmean_10m" in out.columns and "Tmax_10m" in out.columns:
        mid10 = (out["Tmax_10m"] + out["Tmin_10m"]) / 2
        out["gdd10_10m"] = (mid10 - tbase).clip(lower=0)

    if "soilT_max" in out.columns:
        soil_mid = (out["soilT_max"] + out["soilT_min"]) / 2
        out["gdd_soil"] = (soil_mid - tbase).clip(lower=0)

    # a heavy-rain day is treated as making no progress
    out["gdd_dry"] = out["gdd10"].where(~out["heavy_rain_day"], 0.0)

    # a heat-stress day is treated as making no progress
    out["gdd_nonstress"] = out["gdd10"].where(~out["heat_day"], 0.0)

    # very humid days count for less, in proportion to how humid they were
    if "RHmean" in out.columns:
        factor = (1.0 - (out["RHmean"] - 80).clip(lower=0) / 100).clip(lower=0.5)
        out["gdd_humid_adj"] = out["gdd10"] * factor

    for c in ["gdd10_10m", "gdd_soil", "gdd_dry", "gdd_nonstress", "gdd_humid_adj"]:
        if c in out.columns:
            out[c] = out[c].round(3)
    return out


def cumulative_gdd(daily, blocks, gdd_cols=("gdd10", "gdd15")):
    """Add up GDD for every block, starting at that block's own planting day.

    Each block was planted on a different date, so each block gets its own
    running total. Day 0 (planting day) contributes nothing, because the plant
    only starts collecting heat after it is in the ground.

    Gives back one row per block per day, with DAT and the running totals.
    """
    frames = []
    for _, b in blocks.dropna(subset=["planting_date"]).iterrows():
        start = b["planting_date"]
        end = start + pd.Timedelta(days=config.CYCLE_END_DAT)
        g = daily[(daily["date"] >= start) & (daily["date"] <= end)].copy()
        if g.empty:
            continue
        g["block"] = b["block"]
        g["zone"] = b["zone"]
        g["planting_date"] = start
        g["DAT"] = (g["date"] - start).dt.days
        for col in gdd_cols:
            # day 0 adds nothing; from day 1 on we keep a running total
            counted = g[col].where(g["DAT"] > 0, 0)
            g["cum_" + col] = counted.cumsum().round(2)
        frames.append(g)

    out = pd.concat(frames, ignore_index=True)
    return out


def gdd_on_survey_days(gdd, surveys, gdd_cols=("cum_gdd10", "cum_gdd15")):
    """Look up each block's running GDD total on the day each stage was recorded."""
    key = gdd[["block", "date"] + list(gdd_cols)]
    out = surveys.merge(key, left_on=["block", "survey_date"],
                        right_on=["block", "date"], how="left")
    return out.drop(columns="date")


# ---------------------------------------------------------------------------
# soil
# ---------------------------------------------------------------------------
def load_soil(path=None, hourly=None):
    """Daily soil temperature and soil wetness.

    These used to come from a separate daily download. They now arrive hour by
    hour inside the main weather file, as the brief asks, so this function
    averages the hourly readings to one row per day for the charts and tables.

    The hourly detail is not thrown away - it stays in the hourly table, and
    soil_hourly_profile() below uses it.
    """
    if hourly is None:
        hourly = clean_hourly(load_hourly(path))
    h = hourly.copy()
    h["date"] = h["datetime"].dt.normalize()
    cols = [c for c in [config.SOIL_TEMP_COL] + config.SOIL_WET_COLS if c in h.columns]
    out = h.groupby("date")[cols].mean().round(3).reset_index()
    return out


def soil_hourly_profile(hourly):
    """How soil temperature and wetness move through an average day.

    Worth looking at because it is the thing the hourly download buys us: a
    daily average cannot show that the soil surface swings through the day
    while the deeper layers barely move.
    """
    h = hourly.copy()
    h["hour"] = h["datetime"].dt.hour
    cols = [c for c in [config.SOIL_TEMP_COL] + config.SOIL_WET_COLS if c in h.columns]
    return h.groupby("hour")[cols].mean().round(3).reset_index()


def elevation_comparison(hourly, verbose=True):
    """Compare air temperature at the two elevations the brief asks for.

    NASA POWER gives air temperature at 2 m and at 10 m. It gives relative
    humidity only at 2 m - there is no 10 m humidity to download - so for
    humidity we report the 2 m relative value alongside specific humidity,
    which is a different measure rather than a different height.
    """
    h = hourly
    rows = []
    for col, label in [("T2M", "Air temperature at 2 m (C)"),
                       ("T10M", "Air temperature at 10 m (C)"),
                       ("RH2M", "Relative humidity at 2 m (%)"),
                       ("QV2M", "Specific humidity at 2 m (g/kg)"),
                       (config.SOIL_TEMP_COL, "Soil/skin temperature (C)")]:
        if col in h.columns:
            rows.append({"variable": label, "column": col,
                         "mean": round(h[col].mean(), 2),
                         "min": round(h[col].min(), 2),
                         "max": round(h[col].max(), 2)})
    out = pd.DataFrame(rows)
    if verbose and "T2M" in h.columns and "T10M" in h.columns:
        diff = (h["T2M"] - h["T10M"])
        print("Air temperature, 2 m minus 10 m: mean %+.2f C, range %+.2f to %+.2f C"
              % (diff.mean(), diff.min(), diff.max()))
        both = h[["T2M", "T10M"]].dropna()
        print("The two elevations correlate at r = %.4f"
              % both["T2M"].corr(both["T10M"]))
    return out
