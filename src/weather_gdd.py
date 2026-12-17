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

    limits = {"T2M": (0, 50),        # air temperature in C
              "RH2M": (0, 100),      # relative humidity in %
              "PRECTOTCORR": (0, 100)}  # rain in mm per hour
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

    daily = h.groupby("date").agg(
        Tmax=("T2M", "max"),
        Tmin=("T2M", "min"),
        Tmean=("T2M", "mean"),
        RHmean=("RH2M", "mean"),
        rain_mm=("PRECTOTCORR", "sum"),
        hours=("T2M", "size"),
    ).reset_index()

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

    for c in ["Tmax", "Tmin", "Tmean", "Tmid", "RHmean", "rain_mm"]:
        daily[c] = daily[c].round(2)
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
def load_soil(path=None):
    """Read the NASA daily soil file (wetness and soil temperature).

    This file is dated by day-of-year, so we turn YEAR + DOY back into a date.
    """
    path = path or config.SOIL_FILE
    lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    header_end = next(i for i, L in enumerate(lines) if "-END HEADER-" in L)

    df = pd.read_csv(path, skiprows=header_end + 1)
    df = df.replace(-999, np.nan)
    df["date"] = (pd.to_datetime(df.YEAR.astype(str), format="%Y")
                  + pd.to_timedelta(df.DOY - 1, unit="D"))
    df = df.dropna(subset=["GWETTOP"]).reset_index(drop=True)
    return df
