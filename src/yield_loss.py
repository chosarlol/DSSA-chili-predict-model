"""
Step 5, part 1: weather stress and the yield-loss model.

Be clear about what this file is. The stress DAYS are counted from real NASA
weather, so they are data. The yield LOSS is not measured anywhere - the field
sheet has columns for harvested kilograms and for rejected fruit, and every
one of them is empty. So the loss is a rule we invented with numbers from
config, and it must always be presented as an assumption, never as a result.

What makes it worth doing at all: every block was planted on a different date,
so each block's flowering window fell on a different stretch of weather and
each block gets its own stress count.
"""

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# stress days
# ---------------------------------------------------------------------------
def stress_days_by_block(gdd):
    """Count the stress days each block lived through, over its whole season.

    gdd already has one row per block per day with that day's weather and the
    crop age, so we only have to add the flags up per block.
    """
    g = gdd.groupby(["zone", "block", "planting_date"])
    out = g.agg(days=("date", "size"),
                heat_days=("heat_day", "sum"),
                heavy_rain_days=("heavy_rain_day", "sum"),
                humid_days=("humid_day", "sum"),
                heat_hours=("heat_hours", "sum"),
                rain_mm=("rain_mm", "sum")).reset_index()
    return out


def stress_days_in_window(gdd, dat_window=None):
    """Count stress days only inside the flowering / fruit-set window.

    Flowering and fruit set are when heat and heavy rain actually cost you
    fruit - a hot day during early leaf growth matters much less. So the loss
    rule only looks at this window. The window itself is an ASSUMPTION
    (config.SENSITIVE_DAT).
    """
    lo, hi = dat_window or config.SENSITIVE_DAT
    w = gdd[(gdd["DAT"] >= lo) & (gdd["DAT"] <= hi)]
    g = w.groupby(["zone", "block", "planting_date"])
    out = g.agg(window_days=("date", "size"),
                heat_days=("heat_day", "sum"),
                heavy_rain_days=("heavy_rain_day", "sum"),
                humid_days=("humid_day", "sum"),
                heat_hours=("heat_hours", "sum"),
                rain_mm=("rain_mm", "sum"),
                window_start=("date", "min"),
                window_end=("date", "max")).reset_index()
    out["rain_mm"] = out["rain_mm"].round(1)
    return out


def stress_days_by_phase(gdd):
    """Group each block's stress days by which growth phase they fell in.

    Useful for the charts and for saying 'the heat landed mostly during X'.
    """
    d = gdd.copy()
    lo, hi = config.SENSITIVE_DAT
    d["phase"] = pd.cut(
        d["DAT"], bins=[-1, 7, lo - 1, hi, 10000],
        labels=["Establishment", "Vegetative", "Flowering & fruit set", "Harvest"])
    g = d.groupby(["block", "phase"], observed=True)
    out = g.agg(days=("date", "size"),
                heat_days=("heat_day", "sum"),
                heavy_rain_days=("heavy_rain_day", "sum"),
                humid_days=("humid_day", "sum"),
                rain_mm=("rain_mm", "sum")).reset_index()
    out["rain_mm"] = out["rain_mm"].round(1)
    return out


# ---------------------------------------------------------------------------
# the loss rule (ASSUMPTION, not measurement)
# ---------------------------------------------------------------------------
def loss_percent(window_table, factor=1.0):
    """Turn a block's stress-day counts into a percentage of yield lost.

    The rule is a straight sum: each stress day costs a fixed slice of yield,
    and the total is capped so the rule cannot produce a silly answer.

        loss % = heat days      x LOSS_PER_HEAT_DAY
               + heavy rain days x LOSS_PER_HEAVY_RAIN_DAY
               + very humid days x LOSS_PER_HUMID_DAY

    'factor' lets us run the whole thing at half and double strength, to show
    how much the answer depends on numbers we made up.
    """
    t = window_table.copy()
    raw = (config.LOSS_PER_HEAT_DAY * t["heat_days"]
           + config.LOSS_PER_HEAVY_RAIN_DAY * t["heavy_rain_days"]
           + config.LOSS_PER_HUMID_DAY * t["humid_days"])
    t["loss_percent_raw"] = (factor * raw).round(2)
    t["loss_percent"] = t["loss_percent_raw"].clip(upper=config.LOSS_CAP).round(2)
    t["loss_factor"] = factor
    return t


def loss_sensitivity(window_table, factors=(0.5, 1.0, 2.0)):
    """Run the loss rule at several strengths and show the range side by side."""
    rows = []
    for f in factors:
        t = loss_percent(window_table, factor=f)
        rows.append({"loss_factor": f,
                     "mean_loss_percent": round(t["loss_percent"].mean(), 2),
                     "min_loss_percent": round(t["loss_percent"].min(), 2),
                     "max_loss_percent": round(t["loss_percent"].max(), 2)})
    return pd.DataFrame(rows)
