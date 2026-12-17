"""
Runs the whole analysis, step by step, and saves every table and chart.

The notebook calls these functions one at a time so each step can be explained
and its check printed. Running this file directly does the whole thing at once:

    python -m src.pipeline
"""

import os
import sys

import pandas as pd

from . import config, clean_field as cf, weather_gdd as wg
from . import model_predict as mp, yield_loss as yl, yield_model as ym, plots


def save(df, name):
    """Save a result table into outputs/tables."""
    config.ensure_output_dirs()
    path = os.path.join(config.OUT_TABLES, name)
    df.to_csv(path, index=False)
    return path


# ---------------------------------------------------------------------------
def step1_field(qc_file=None):
    """Step 1: load and clean the field sheet, and split it into categories."""
    print("Reading:", os.path.basename(qc_file or config.QC_FILE))
    df = cf.load_qc_sheet(qc_file)
    print("Field sheet loaded: %d rows, %d columns" % df.shape)

    blocks = cf.build_block_table(df)
    cf.check(blocks, "block table")
    print("  blocks with a planting date: %d" % blocks.planting_date.notna().sum())
    print("  planting dates run %s to %s"
          % (blocks.planting_date.min().date(), blocks.planting_date.max().date()))

    surveys = cf.build_survey_table(blocks)
    cf.check(surveys, "survey table (one row per block per stage)", "survey_date")

    cats = cf.build_category_tables(df, blocks)
    print("\nOne table per category (the teacher's rule):")
    for name in sorted(cats):
        t = cats[name]
        print("  %-15s %5d rows, %3d blocks, mean value %7.2f"
              % (name, len(t), t.block.nunique(), t.value.mean()))

    save(blocks, "blocks.csv")
    save(surveys, "survey_dates.csv")
    for name, t in cats.items():
        save(t, "category_%s.csv" % name)
    return df, blocks, surveys, cats


def step2_weather():
    """Step 2: clean the hourly weather and build the daily table."""
    hourly = wg.load_hourly()
    print("Hourly weather loaded: %d rows" % len(hourly))
    hourly = wg.clean_hourly(hourly)
    wg.check(hourly, "hourly weather after cleaning", "datetime")

    daily = wg.daily_table(hourly)
    daily = wg.add_gdd(daily)
    wg.check(daily, "daily weather", "date")

    print("\nThe season in one line:")
    print("  %d complete days, %s to %s"
          % (len(daily), daily.date.min().date(), daily.date.max().date()))
    print("  highs %.1f to %.1f C, lows %.1f to %.1f C"
          % (daily.Tmax.min(), daily.Tmax.max(), daily.Tmin.min(), daily.Tmin.max()))
    print("  total rain %.0f mm, mean humidity %.1f %%"
          % (daily.rain_mm.sum(), daily.RHmean.mean()))
    print("  heat days %d (%d hours), heavy-rain days %d, very-humid days %d"
          % (daily.heat_day.sum(), daily.heat_hours.sum(),
             daily.heavy_rain_day.sum(), daily.humid_day.sum()))

    soil = wg.load_soil()
    wg.check(soil, "daily soil", "date")

    save(daily, "daily_weather.csv")
    save(soil, "daily_soil.csv")
    return daily, soil


def step3_gdd(daily, blocks, surveys):
    """Step 3: add up GDD from each block's own planting day."""
    gdd = wg.cumulative_gdd(daily, blocks)
    wg.check(gdd, "cumulative GDD (one row per block per day)", "date")
    print("  blocks covered: %d, crop age reaches %d DAT"
          % (gdd.block.nunique(), gdd.DAT.max()))
    print("  mean GDD per day: %.2f (base %g C)" % (daily.gdd10.mean(), config.TBASE))

    gdd_surveys = wg.gdd_on_survey_days(gdd, surveys)
    have = gdd_surveys.cum_gdd10.notna().sum()
    print("  survey days matched to a GDD total: %d of %d" % (have, len(gdd_surveys)))

    save(gdd[["zone", "block", "date", "DAT", "Tmid", "gdd10", "cum_gdd10",
              "cum_gdd15"]], "gdd_by_block.csv")
    save(gdd_surveys, "gdd_on_survey_days.csv")
    return gdd, gdd_surveys


def step4_stages(gdd, gdd_surveys, cats):
    """Step 4: calibrate the thresholds, predict, and test honestly."""
    # Stages 7, 8 and 9 are windows in the sheet ("75-150 DAT"), not single
    # events, so a single threshold means nothing for them. We keep the stages
    # the sheet gives a fixed day for.
    scheduled = gdd_surveys[gdd_surveys.stage_no.isin(config.SCHEDULED_STAGES)]

    thresholds = mp.calibrate_thresholds(scheduled)
    print("GDD threshold for each stage (median across blocks):")
    print(thresholds.to_string(index=False))

    predicted = mp.predict_stage_dates(gdd, thresholds)
    fitted = mp.compare_to_surveys(predicted, scheduled)
    print("\nError when the thresholds are fitted on ALL blocks (optimistic):")
    print(mp.error_summary(fitted).to_string(index=False))

    lobo = mp.leave_one_block_out(gdd, scheduled)
    print("\nError when each block is predicted by thresholds from the OTHER blocks:")
    print(mp.error_summary(lobo).to_string(index=False))

    vs = mp.model_vs_baseline(lobo, scheduled)
    print("\nIs the GDD model better than just using the schedule?")
    print(vs.to_string(index=False))

    flower_onset = mp.flowering_onset(cats["flowers"]) if "flowers" in cats else None
    fruit_onset = (mp.fruit_set_onset(cats["young_fruits"])
                   if "young_fruits" in cats else None)
    if flower_onset is not None:
        print("\nWhen did flowering really start? (from the share of plants flowering)")
        print("  half-flowering day, across blocks: %.1f to %.1f DAT, median %.1f"
              % (flower_onset.half_flowering_DAT.min(),
                 flower_onset.half_flowering_DAT.max(),
                 flower_onset.half_flowering_DAT.median()))

    save(thresholds, "stage_gdd_thresholds.csv")
    save(predicted, "stage_dates_predicted.csv")
    save(fitted, "stage_error_fitted.csv")
    save(lobo, "stage_error_leave_one_out.csv")
    save(vs, "model_vs_baseline.csv")
    if flower_onset is not None:
        save(flower_onset, "flowering_onset.csv")
    if fruit_onset is not None:
        save(fruit_onset, "fruitset_onset.csv")
    return thresholds, predicted, fitted, lobo, vs, flower_onset, fruit_onset


def step5_yield(gdd, df):
    """Step 5: stress days, the assumed loss, and the yield estimate."""
    measured = ym.check_measured_yield(df)
    print("Measured harvest columns in the field sheet with any data: %s"
          % (measured if measured else "NONE - every weight column is empty"))

    by_block = yl.stress_days_by_block(gdd)
    window = yl.stress_days_in_window(gdd)
    by_phase = yl.stress_days_by_phase(gdd)
    print("\nStress days inside the flowering window (%d-%d DAT), across %d blocks:"
          % (config.SENSITIVE_DAT[0], config.SENSITIVE_DAT[1], len(window)))
    print("  heat days      : %d to %d (median %.0f)"
          % (window.heat_days.min(), window.heat_days.max(), window.heat_days.median()))
    print("  heavy-rain days: %d to %d (median %.0f)"
          % (window.heavy_rain_days.min(), window.heavy_rain_days.max(),
             window.heavy_rain_days.median()))
    print("  very-humid days: %d to %d (median %.0f)"
          % (window.humid_days.min(), window.humid_days.max(),
             window.humid_days.median()))

    loss = yl.loss_percent(window)
    print("\nAssumed weather loss: %.2f%% to %.2f%% (median %.2f%%)"
          % (loss.loss_percent.min(), loss.loss_percent.max(),
             loss.loss_percent.median()))

    sens = yl.loss_sensitivity(window)
    print("\nHow much does the made-up loss rate matter?")
    print(sens.to_string(index=False))

    block_yield = ym.yield_by_block(loss)
    summary = ym.yield_summary(loss)
    print("\nYield estimate for the whole farm:")
    print(summary.to_string(index=False))

    daily_y = ym.daily_yield(block_yield)
    farm = ym.farm_daily_total(daily_y)

    save(by_block, "stress_days_by_block.csv")
    save(window, "stress_days_in_window.csv")
    save(by_phase, "stress_days_by_phase.csv")
    save(loss, "yield_loss_by_block.csv")
    save(sens, "yield_loss_sensitivity.csv")
    save(block_yield, "yield_by_block.csv")
    save(summary, "yield_summary.csv")
    save(daily_y, "daily_yield.csv")
    save(farm, "daily_yield_farm_total.csv")
    return window, loss, block_yield, summary, daily_y, farm


def step6_charts(daily, soil, gdd, thresholds, lobo, vs,
                 flower_onset, fruit_onset, loss, farm, cats, gdd_surveys=None,
                 blocks=None):
    """Step 6: draw and save every chart."""
    made = [
        plots.planting_dates(blocks),
        plots.daily_temperature(daily),
        plots.daily_rain(daily),
        plots.daily_humidity(daily),
        plots.soil_wetness(soil),
        plots.cumulative_gdd_by_block(gdd, thresholds, gdd_surveys),
        plots.gdd_linear_check(daily, gdd),
        plots.prediction_error(lobo),
        plots.model_vs_baseline(vs),
        plots.stress_calendar(daily),
        plots.loss_by_block(loss),
        plots.cumulative_harvest(farm),
        plots.category_spread(cats),
    ]
    if flower_onset is not None and fruit_onset is not None:
        made.append(plots.flowers_and_fruits(flower_onset, fruit_onset))
    for p in made:
        print("saved", os.path.basename(p))
    return made


def use_output_folder(tag=None):
    """Send results to a sub-folder, so a test run cannot overwrite real ones.

    With tag="test" the tables and charts go to outputs/tables/test and
    outputs/charts/test instead of the main folders.
    """
    base_t = os.path.join(config.ROOT, "outputs", "tables")
    base_c = os.path.join(config.ROOT, "outputs", "charts")
    config.OUT_TABLES = os.path.join(base_t, tag) if tag else base_t
    config.OUT_CHARTS = os.path.join(base_c, tag) if tag else base_c
    config.ensure_output_dirs()
    return config.OUT_TABLES, config.OUT_CHARTS


def run_all(qc_file=None, tag=None):
    """Do every step in order.

    Pass qc_file to run against a different sheet, and tag to keep its results
    apart from the real ones, e.g.
        pipeline.run_all(config.QC_FILE_TEST, tag="test")
    """
    use_output_folder(tag)
    print("Results will be written to:")
    print("  tables ->", config.OUT_TABLES)
    print("  charts ->", config.OUT_CHARTS)
    print()
    print("=" * 72, "\nSTEP 1 - FIELD SHEET\n", "=" * 72, sep="")
    df, blocks, surveys, cats = step1_field(qc_file)

    print("\n" + "=" * 72, "\nSTEP 2 - WEATHER\n", "=" * 72, sep="")
    daily, soil = step2_weather()

    print("\n" + "=" * 72, "\nSTEP 3 - GROWING DEGREE DAYS\n", "=" * 72, sep="")
    gdd, gdd_surveys = step3_gdd(daily, blocks, surveys)

    print("\n" + "=" * 72, "\nSTEP 4 - STAGE DATES\n", "=" * 72, sep="")
    (thresholds, predicted, fitted, lobo, vs,
     flower_onset, fruit_onset) = step4_stages(gdd, gdd_surveys, cats)

    print("\n" + "=" * 72, "\nSTEP 5 - STRESS AND YIELD\n", "=" * 72, sep="")
    window, loss, block_yield, summary, daily_y, farm = step5_yield(gdd, df)

    print("\n" + "=" * 72, "\nSTEP 6 - CHARTS\n", "=" * 72, sep="")
    step6_charts(daily, soil, gdd, thresholds, lobo, vs,
                 flower_onset, fruit_onset, loss, farm, cats, gdd_surveys, blocks)
    print("\nDone.")


if __name__ == "__main__":
    # "python -m src.pipeline test" runs against management's test sheet.
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg.lower() == "test":
        run_all(config.QC_FILE_TEST, tag="test")
    else:
        run_all()
