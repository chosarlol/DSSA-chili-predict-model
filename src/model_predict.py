"""
Step 4: predicting the date of each growth stage.

The model is deliberately simple: one GDD threshold per stage.

  - To CALIBRATE, we look at how much heat the plants had collected on the day
    each stage was recorded, and take the middle value across blocks.
  - To PREDICT, we walk forward through a block's running GDD total and pick
    the first day it reaches that threshold.

Why simple: the stage dates in the sheet are a fixed schedule (0, 7, 30, 45,
60, 75 DAT), not dates somebody observed the plants reach. A clever model
fitted to a schedule would only learn the schedule. The honest question we CAN
ask is the one below in leave_one_block_out().
"""

import numpy as np
import pandas as pd

try:
    from statistics import NormalDist
except ImportError:      # very old Python
    NormalDist = None

from . import config


# ---------------------------------------------------------------------------
# calibrate
# ---------------------------------------------------------------------------
def calibrate_thresholds(gdd_surveys, col="cum_gdd10", blocks_to_use=None):
    """Work out one GDD threshold per stage.

    For each stage we take the MIDDLE (median) of the running GDD totals that
    the blocks had on the day that stage was recorded. The median is used
    rather than the average so one odd block cannot drag the threshold.
    """
    d = gdd_surveys.dropna(subset=[col])
    if blocks_to_use is not None:
        d = d[d["block"].isin(blocks_to_use)]
    out = (d.groupby(["stage_no", "stage"])[col]
             .agg(threshold_gdd="median", n_blocks="count",
                  spread_gdd=lambda s: s.max() - s.min())
             .reset_index())
    out["threshold_gdd"] = out["threshold_gdd"].round(1)
    out["spread_gdd"] = out["spread_gdd"].round(1)
    return out


# ---------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------
def predict_stage_dates(gdd, thresholds, col="cum_gdd10"):
    """For every block and stage, the first day the block reaches the threshold.

    'First day it reaches' is the honest reading of a threshold model: the
    stage happens as soon as enough heat has been collected, not on the day
    that happens to be closest to the threshold.
    """
    rows = []
    thr = dict(zip(thresholds["stage_no"], thresholds["threshold_gdd"]))
    names = dict(zip(thresholds["stage_no"], thresholds["stage"]))

    for block, g in gdd.groupby("block"):
        g = g.sort_values("DAT")
        for stage_no, threshold in thr.items():
            reached = g[g[col] >= threshold]
            if reached.empty:
                # the block never collected that much heat inside the season
                rows.append({"block": block, "stage_no": stage_no,
                             "stage": names[stage_no], "threshold_gdd": threshold,
                             "predicted_date": pd.NaT, "predicted_DAT": np.nan})
            else:
                first = reached.iloc[0]
                rows.append({"block": block, "stage_no": stage_no,
                             "stage": names[stage_no], "threshold_gdd": threshold,
                             "predicted_date": first["date"],
                             "predicted_DAT": int(first["DAT"])})
    return pd.DataFrame(rows).sort_values(["block", "stage_no"]).reset_index(drop=True)


def compare_to_surveys(predicted, gdd_surveys):
    """Put the predicted date next to the recorded date and give the error in days.

    A positive error means the model predicted the stage LATER than the sheet
    recorded it.
    """
    actual = gdd_surveys[["block", "stage_no", "stage", "survey_date", "DAT",
                          "scheduled_DAT"]]
    out = predicted.merge(actual, on=["block", "stage_no", "stage"], how="inner")
    out["error_days"] = (out["predicted_date"] - out["survey_date"]).dt.days
    return out


def error_summary(comparison):
    """One row per stage: how big the errors are.

    MAE is the average size of the error ignoring its direction - the number to
    quote as 'typically wrong by this many days'.
    """
    g = comparison.dropna(subset=["error_days"]).groupby(["stage_no", "stage"])
    out = g["error_days"].agg(
        n="count", mean_error="mean",
        MAE=lambda s: s.abs().mean(),
        worst=lambda s: s.abs().max()).reset_index()
    return out.round(2)


# ---------------------------------------------------------------------------
# the honest test
# ---------------------------------------------------------------------------
def leave_one_block_out(gdd, gdd_surveys, col="cum_gdd10"):
    """Calibrate on every block except one, then predict that one block.

    This is the test that is NOT circular. Each block is planted on its own
    date, so it lived through its own stretch of weather. If the thresholds
    taken from the other 97 blocks still land on the held-out block's dates,
    the heat rule is carrying real information and not just memorising.
    """
    all_blocks = sorted(gdd_surveys["block"].dropna().unique())
    rows = []
    for held in all_blocks:
        others = [b for b in all_blocks if b != held]
        thr = calibrate_thresholds(gdd_surveys, col=col, blocks_to_use=others)
        pred = predict_stage_dates(gdd[gdd["block"] == held], thr, col=col)
        rows.append(compare_to_surveys(pred, gdd_surveys[gdd_surveys["block"] == held]))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# when did flowering and fruit set REALLY start?
# ---------------------------------------------------------------------------
def flowering_onset(flowers_table, spread_days=None):
    """Estimate the day half the plants in a block were flowering.

    The sheet records flowers per plant on one day only (45 DAT), so we cannot
    watch flowering begin. What we CAN use is the SHARE of plants already
    flowering on that day:

      - if only a few plants are flowering, the block is at the very start,
        so the half-way day is still ahead;
      - if nearly all are flowering, the half-way day has already passed.

    We assume flowering dates in a block are spread in a bell shape with the
    standard deviation given by spread_days, and read the half-way day off that
    curve. The spread is an ASSUMPTION, so config has smaller and larger
    values to check against.
    """
    spread = config.FLOWER_SPREAD_DAYS if spread_days is None else spread_days
    rows = []
    for block, g in flowers_table.groupby("block"):
        n = len(g)
        n_flowering = int((g["value"] > 0).sum())
        share = n_flowering / n if n else np.nan
        dat = g["DAT"].iloc[0]

        # Turn the share into 'how many days past the half-way point we are'.
        # share 0.5 -> 0 days; share 0.84 -> +1 spread; share 0.16 -> -1 spread.
        if NormalDist is None or not (0 < share < 1):
            offset = 0.0 if share == 0.5 else np.nan
        else:
            offset = NormalDist().inv_cdf(share) * spread

        rows.append({"block": block, "survey_DAT": dat,
                     "n_plants": n, "n_flowering": n_flowering,
                     "share_flowering": round(share, 3) if share == share else np.nan,
                     "half_flowering_DAT": round(dat - offset, 1)
                     if offset == offset else np.nan,
                     "spread_days": spread})
    return pd.DataFrame(rows).sort_values("block").reset_index(drop=True)


def fruit_set_onset(fruits_table):
    """Estimate when fruit set started, from young fruits per plant.

    Young fruits are counted at 60 DAT. The lecture slide says young fruits
    appear about 1-2 weeks after flowering, so we report the window that
    implies rather than pretending to a single day.
    """
    rows = []
    lo, hi = config.FRUIT_LAG_DAYS
    for block, g in fruits_table.groupby("block"):
        n = len(g)
        n_with = int((g["value"] > 0).sum())
        dat = g["DAT"].iloc[0]
        rows.append({"block": block, "survey_DAT": dat, "n_plants": n,
                     "n_with_fruit": n_with,
                     "share_with_fruit": round(n_with / n, 3) if n else np.nan,
                     "mean_fruits_per_plant": round(g["value"].mean(), 2),
                     "flowering_implied_earliest_DAT": dat - hi,
                     "flowering_implied_latest_DAT": dat - lo})
    return pd.DataFrame(rows).sort_values("block").reset_index(drop=True)


# ---------------------------------------------------------------------------
# is the GDD model actually worth anything?
# ---------------------------------------------------------------------------
def baseline_fixed_dat(gdd_surveys):
    """The dumbest possible model: 'the stage happens on its scheduled day'.

    Any model has to beat this to be worth using. We must report this honestly,
    because for stages 1-6 the sheet's recorded dates ARE the schedule
    (planting date + 0, 7, 30, 45, 60, 75 days), so this baseline cannot really
    be beaten on those stages - it is right by construction.
    """
    d = gdd_surveys.dropna(subset=["scheduled_DAT"]).copy()
    d["baseline_error_days"] = d["DAT"] - d["scheduled_DAT"]
    g = d.groupby(["stage_no", "stage"])["baseline_error_days"]
    return g.agg(n="count", mean_error="mean",
                 MAE=lambda s: s.abs().mean(),
                 worst=lambda s: s.abs().max()).reset_index().round(2)


def model_vs_baseline(lobo_comparison, gdd_surveys):
    """Put the GDD model's error next to the schedule baseline's error."""
    model = error_summary(lobo_comparison)[["stage_no", "stage", "n", "MAE"]]
    model = model.rename(columns={"MAE": "MAE_gdd_model"})
    base = baseline_fixed_dat(gdd_surveys)[["stage_no", "stage", "MAE"]]
    base = base.rename(columns={"MAE": "MAE_schedule_baseline"})
    out = model.merge(base, on=["stage_no", "stage"], how="outer")
    out["gdd_better_by_days"] = (out["MAE_schedule_baseline"]
                                 - out["MAE_gdd_model"]).round(2)
    return out.sort_values("stage_no").reset_index(drop=True)
