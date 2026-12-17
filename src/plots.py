"""
All the charts, in one place.

Each function makes one chart, saves it into outputs/charts, and gives back the
file path so the notebook can show it.

About the colours: they are the Okabe-Ito set, which is built to stay
distinguishable for people with colour-blindness. I checked every pair of
colours in this palette for separation under simulated red-blind, green-blind
and blue-blind vision, and all pairs pass. The old palette had two pairs
(green/grey and orange/yellow) that collapsed into each other, so it was
replaced.
"""

import matplotlib
matplotlib.use("Agg")           # draw to a file, no window needed
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import os

from . import config

# Colour-blind-safe categorical colours, used in this fixed order.
BLUE, ORANGE, GREEN, AMBER, GREY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#555555"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 110, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.8,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": "#333333",
    "text.color": "#222222", "xtick.color": "#555555", "ytick.color": "#555555",
    "font.size": 10, "axes.titleweight": "bold", "axes.titlesize": 11,
    "legend.frameon": False,
})


def _save(fig, name):
    """Save a chart into outputs/charts and close it."""
    config.ensure_output_dirs()
    path = os.path.join(config.OUT_CHARTS, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def _date_axis(ax):
    """Show dates on the x axis as '04 Jul' instead of a long timestamp."""
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))


# ---------------------------------------------------------------------------
# Step 1 - the blocks
# ---------------------------------------------------------------------------
def planting_dates(blocks, name="1a_planting_dates.png"):
    """When each block was planted.

    This is the chart that justifies the whole study design: the blocks went in
    over more than three months, so each one met a different stretch of weather.
    """
    b = blocks.dropna(subset=["planting_date"]).sort_values("planting_date")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(b.planting_date, range(len(b)), lw=0, marker="o", ms=4, color=BLUE)
    ax.set_xlabel("Planting date")
    ax.set_ylabel("Blocks (earliest first)")
    ax.set_title("The %d blocks were planted over more than three months" % len(b))
    _date_axis(ax)
    return _save(fig, name)


# ---------------------------------------------------------------------------
# Step 2 - weather
# ---------------------------------------------------------------------------
def daily_temperature(daily, name="2a_daily_temperature.png"):
    """Daily high and low temperature, with the heat-stress line marked."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily.date, daily.Tmax, lw=2, color=ORANGE, label="Daily high")
    ax.plot(daily.date, daily.Tmin, lw=2, color=BLUE, label="Daily low")
    ax.axhline(config.HEAT_C, lw=1.5, ls="--", color=GREY,
               label="Heat-stress limit (%g C, assumed)" % config.HEAT_C)
    ax.set_ylabel("Air temperature (C)")
    ax.set_title("Daily high and low temperature at the field")
    ax.legend(loc="lower left", ncol=3, fontsize=9)
    _date_axis(ax)
    return _save(fig, name)


def daily_rain(daily, name="2b_daily_rain.png"):
    """Rain each day, with heavy-rain days picked out."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    heavy = daily.rain_mm >= config.HEAVY_DAY_MM
    ax.bar(daily.date[~heavy], daily.rain_mm[~heavy], color=BLUE, width=1.0,
           label="Rain (mm)")
    ax.bar(daily.date[heavy], daily.rain_mm[heavy], color=ORANGE, width=1.0,
           label="Heavy-rain day (>= %g mm, assumed)" % config.HEAVY_DAY_MM)
    ax.set_ylabel("Rain (mm)")
    ax.set_title("Rain each day, total %.0f mm over the season" % daily.rain_mm.sum())
    ax.legend(loc="upper right", fontsize=9)
    _date_axis(ax)
    return _save(fig, name)


def daily_humidity(daily, name="2c_daily_humidity.png"):
    """Average humidity each day, and how many hours were very humid."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily.date, daily.RHmean, lw=2, color=GREEN, label="Mean humidity (%)")
    ax.set_ylabel("Relative humidity (%)")
    ax.set_title("Daily mean humidity (mean over the season: %.1f %%)"
                 % daily.RHmean.mean())
    ax.legend(loc="lower left", fontsize=9)
    _date_axis(ax)
    return _save(fig, name)


def soil_wetness(soil, name="2d_soil_wetness.png"):
    """NASA's soil wetness at three depths."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(soil.date, soil.GWETTOP, lw=2, color=BLUE, label="Surface")
    ax.plot(soil.date, soil.GWETROOT, lw=2, color=GREEN, label="Root zone")
    ax.plot(soil.date, soil.GWETPROF, lw=2, color=AMBER, label="Whole profile")
    ax.set_ylabel("Soil wetness (0 = dry, 1 = saturated)")
    ax.set_title("Soil wetness at the field (NASA POWER)")
    ax.legend(loc="lower left", ncol=3, fontsize=9)
    _date_axis(ax)
    return _save(fig, name)


# ---------------------------------------------------------------------------
# Step 3 - GDD
# ---------------------------------------------------------------------------
def cumulative_gdd_by_block(gdd, thresholds=None, gdd_surveys=None,
                            name="3a_cumulative_gdd_by_block.png"):
    """Every block's running heat total, and how much the blocks differ.

    Left: one thin line per block. They sit almost on top of each other, which
    is the real result - in this climate every block collects heat at nearly
    the same rate, so the lines barely separate.

    Right: because the left panel hides the differences, this panel shows them
    directly - the range of heat collected by the day each stage was recorded.
    That spread is what limits how precisely a threshold can predict a date.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2),
                             gridspec_kw={"width_ratios": [1.45, 1]})

    ax = axes[0]
    for _, g in gdd.groupby("block"):
        ax.plot(g.DAT, g.cum_gdd10, lw=0.6, color=BLUE, alpha=0.3)
    ax.plot([], [], lw=2, color=BLUE,
            label="One line per block (%d blocks)" % gdd.block.nunique())

    if thresholds is not None:
        for _, r in thresholds.iterrows():
            if r.stage_no == 1:
                continue
            ax.axhline(r.threshold_gdd, lw=1.1, ls="--", color=ORANGE, alpha=0.9)
            # label inside the axes, on the left, so nothing spills off the edge
            ax.text(2, r.threshold_gdd + 45, r.stage, fontsize=8, color=GREY)
        ax.plot([], [], lw=1.1, ls="--", color=ORANGE, label="Stage threshold")

    ax.set_xlabel("Days after transplanting (DAT)")
    ax.set_ylabel("Cumulative GDD (base %g C)" % config.TBASE)
    ax.set_title("Heat collected since planting")
    ax.legend(loc="lower right", fontsize=9)

    ax2 = axes[1]
    if gdd_surveys is not None:
        d = gdd_surveys.dropna(subset=["cum_gdd10", "scheduled_DAT"])
        g = d.groupby(["stage_no", "stage"])["cum_gdd10"]
        stats = g.agg(["min", "median", "max", "count"]).reset_index()
        stats = stats[stats.stage_no != 1]
        y = np.arange(len(stats))
        ax2.hlines(y, stats["min"], stats["max"], lw=6, color=BLUE, alpha=0.35)
        ax2.plot(stats["median"], y, "o", ms=8, color=BLUE, label="Median block")
        ax2.plot([], [], lw=6, color=BLUE, alpha=0.35, label="Range across blocks")
        gdd_per_day = max(gdd.gdd10.mean(), 1e-9)
        for yi, (_, r) in zip(y, stats.iterrows()):
            spread = r["max"] - r["min"]
            ax2.text(r["max"] + 70, yi,
                     "spread %.0f GDD (%.1f days)" % (spread, spread / gdd_per_day),
                     va="center", fontsize=7.5, color=GREY)
        ax2.set_yticks(y)
        ax2.set_yticklabels(stats.stage)
        ax2.invert_yaxis()
        ax2.set_xlabel("Cumulative GDD on the recorded day")
        ax2.set_title("How much blocks differ at each stage")
        ax2.set_xlim(0, stats["max"].max() * 1.55)
        ax2.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


def gdd_linear_check(daily, gdd, name="3b_gdd_linear_and_base_check.png"):
    """Two small charts: is GDD just a straight line, and does the base matter?"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    # left: one block's cumulative GDD against a straight line
    one = gdd[gdd.block == sorted(gdd.block.unique())[0]]
    fit = np.polyfit(one.DAT, one.cum_gdd10, 1)
    r2 = np.corrcoef(one.DAT, one.cum_gdd10)[0, 1] ** 2
    axes[0].plot(one.DAT, one.cum_gdd10, lw=2.5, color=BLUE, label="Actual GDD")
    axes[0].plot(one.DAT, np.polyval(fit, one.DAT), lw=1.5, ls="--", color=ORANGE,
                 label="Straight line (R2 = %.4f)" % r2)
    axes[0].set_xlabel("DAT"); axes[0].set_ylabel("Cumulative GDD")
    axes[0].set_title("Block %s: GDD is nearly a straight line" % one.block.iloc[0])
    axes[0].legend(loc="upper left", fontsize=8)

    # right: base 10 vs base 15
    axes[1].plot(one.DAT, one.cum_gdd10, lw=2.5, color=BLUE, label="Base 10 C")
    axes[1].plot(one.DAT, one.cum_gdd15, lw=2.5, color=AMBER, label="Base 15 C")
    axes[1].set_xlabel("DAT"); axes[1].set_ylabel("Cumulative GDD")
    axes[1].set_title("Base temperature changes the scale")
    axes[1].legend(loc="upper left", fontsize=8)
    return _save(fig, name)


# ---------------------------------------------------------------------------
# Step 4 - stage prediction
# ---------------------------------------------------------------------------
def prediction_error(comparison, name="4a_prediction_error_by_stage.png"):
    """How wrong the GDD model was, stage by stage.

    One dot per block per stage, so the spread is visible rather than hidden
    behind an average.
    """
    d = comparison.dropna(subset=["error_days"])
    stages = d.groupby("stage_no")["stage"].first()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    rng = np.random.default_rng(0)
    for i, (sno, sname) in enumerate(stages.items()):
        vals = d[d.stage_no == sno].error_days.values
        jitter = rng.uniform(-0.16, 0.16, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=16, color=BLUE,
                   alpha=0.5, edgecolor="none")
        ax.plot([i - 0.3, i + 0.3], [vals.mean()] * 2, lw=2.5, color=ORANGE)
    ax.plot([], [], "o", color=BLUE, alpha=0.6, label="One block")
    ax.plot([], [], lw=2.5, color=ORANGE, label="Average error")
    ax.axhline(0, lw=1.2, color=GREY)
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels(stages.values, rotation=20, ha="right")
    ax.set_ylabel("Predicted minus recorded (days)")
    ax.set_title("GDD model error by stage (positive = predicted too late)")
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, name)


def model_vs_baseline(table, name="4b_model_vs_baseline.png"):
    """The GDD model's error next to the 'just use the schedule' error."""
    d = table.dropna(subset=["MAE_gdd_model"])
    x = np.arange(len(d)); w = 0.38
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(x - w/2, d.MAE_gdd_model, w, color=BLUE, label="GDD threshold model")
    ax.bar(x + w/2, d.MAE_schedule_baseline, w, color=AMBER,
           label="Just use the fixed schedule")
    for xi, v in zip(x - w/2, d.MAE_gdd_model):
        ax.text(xi, v + 0.02, "%.2f" % v, ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(d.stage, rotation=20, ha="right")
    ax.set_ylabel("Average error (days)")
    ax.set_title("The GDD model does not beat the schedule it was trained on")
    ax.legend(loc="upper left", fontsize=9)
    return _save(fig, name)


def flowers_and_fruits(flower_onset, fruit_onset,
                       name="4c_flowers_and_fruits.png"):
    """What share of plants were flowering, and how many young fruits they had."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(flower_onset.share_flowering.dropna() * 100, bins=16, color=BLUE)
    axes[0].set_xlabel("Plants flowering at 45 DAT (%)")
    axes[0].set_ylabel("Number of blocks")
    axes[0].set_title("Flowering at the 45 DAT check")

    axes[1].hist(fruit_onset.mean_fruits_per_plant.dropna(), bins=16, color=GREEN)
    axes[1].set_xlabel("Mean young fruits per plant at 60 DAT")
    axes[1].set_ylabel("Number of blocks")
    axes[1].set_title("Young fruits at the 60 DAT check")
    return _save(fig, name)


# ---------------------------------------------------------------------------
# Step 5 - stress and yield
# ---------------------------------------------------------------------------
def stress_calendar(daily, name="5a_stress_calendar.png"):
    """Which days of the season were stressful, and in what way."""
    fig, ax = plt.subplots(figsize=(10, 2.6))
    ax.scatter(daily.date[daily.heat_day], np.full(daily.heat_day.sum(), 3),
               s=18, color=ORANGE, label="Heat day")
    ax.scatter(daily.date[daily.heavy_rain_day],
               np.full(daily.heavy_rain_day.sum(), 2),
               s=18, color=BLUE, label="Heavy-rain day")
    ax.scatter(daily.date[daily.humid_day], np.full(daily.humid_day.sum(), 1),
               s=18, color=GREEN, label="Very-humid day")
    ax.set_yticks([1, 2, 3])
    ax.set_yticklabels(["Very humid", "Heavy rain", "Heat"])
    ax.set_ylim(0.4, 3.6)
    ax.set_title("Stress days across the season (limits are assumptions)")
    ax.legend(loc="upper right", ncol=3, fontsize=9)
    _date_axis(ax)
    return _save(fig, name)


def loss_by_block(loss_table, name="5b_loss_by_block.png"):
    """Assumed weather loss for each block, ordered by planting date."""
    d = loss_table.sort_values("planting_date")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(range(len(d)), d.loss_percent, color=ORANGE, width=0.9)
    ax.set_xlabel("Blocks, in planting-date order (earliest first)")
    ax.set_ylabel("Assumed yield loss (%)")
    ax.set_title("Assumed weather loss per block - later plantings met less heat")
    return _save(fig, name)


def cumulative_harvest(farm_daily, name="5c_cumulative_harvest.png"):
    """The farm's running harvest total over the picking season."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(farm_daily.date, farm_daily.cumulative_kg / 1000, lw=2.5, color=GREEN,
            label="Cumulative harvest")
    ax.set_ylabel("Cumulative harvest (tonnes)")
    ax.set_title("Estimated cumulative harvest, all blocks (assumes %g kg/plant)"
                 % config.YIELD_KG_BASE)
    ax.legend(loc="upper left", fontsize=9)
    _date_axis(ax)
    return _save(fig, name)


def category_spread(cat_tables, name="5d_category_spread.png"):
    """One small chart per measured category, showing the spread between blocks."""
    names = [k for k in ["vigor", "height", "canopy", "branching", "flowers",
                         "young_fruits", "fruit_length", "fruit_diameter"]
             if k in cat_tables]
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.4))
    for ax, nm in zip(axes.ravel(), names):
        per_block = cat_tables[nm].groupby("block")["value"].mean()
        ax.hist(per_block, bins=14, color=BLUE)
        ax.set_title(nm.replace("_", " "), fontsize=10)
        ax.set_xlabel("block mean")
        ax.set_ylabel("blocks")
    for ax in axes.ravel()[len(names):]:
        ax.set_visible(False)
    fig.suptitle("Each category fitted on its own: spread of block means",
                 fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def clock_comparison(table, name="4d_which_clock_predicts_best.png"):
    """Average error of each rival "clock" for predicting the stage dates.

    The bar to look at is `days` - the one that uses no weather at all.
    """
    d = table.sort_values("MAE_days")
    colors = [AMBER if c == "days" else BLUE for c in d.clock]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.barh(range(len(d)), d.MAE_days, color=colors)
    for i, v in enumerate(d.MAE_days):
        ax.text(v + 0.05, i, "%.2f" % v, va="center", fontsize=8.5)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(d.clock)
    ax.invert_yaxis()
    ax.set_xlabel("Average error (days) - lower is better")
    ax.set_xlim(0, d.MAE_days.max() * 1.25)
    ax.set_title("No weather clock beats simply counting days")
    ax.plot([], [], lw=6, color=AMBER, label="no weather used")
    ax.plot([], [], lw=6, color=BLUE, label="uses weather")
    ax.legend(loc="center right", fontsize=9)
    return _save(fig, name)


def soil_day_profile(profile, name="2e_soil_through_the_day.png"):
    """Soil temperature and wetness hour by hour through an average day.

    This is what the hourly soil download buys us: the surface swings through
    the day while the deeper layers barely move. A daily average hides it.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].plot(profile.hour, profile[config.SOIL_TEMP_COL], lw=2.5, color=ORANGE)
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("Soil temperature (C)")
    axes[0].set_title("Soil surface swings through the day")
    axes[0].set_xticks(range(0, 24, 4))

    labels = {"GWETTOP": "Surface", "GWETROOT": "Root zone", "GWETPROF": "Whole profile"}
    for col, colour in zip(config.SOIL_WET_COLS, [BLUE, GREEN, AMBER]):
        if col in profile.columns:
            axes[1].plot(profile.hour, profile[col], lw=2.5, color=colour,
                         label=labels.get(col, col))
    axes[1].set_xlabel("Hour of day")
    axes[1].set_ylabel("Soil wetness (0-1)")
    axes[1].set_title("Deeper soil barely moves")
    axes[1].set_xticks(range(0, 24, 4))
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    return _save(fig, name)
