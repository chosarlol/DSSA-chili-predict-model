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
    daily = wg.add_weather_clocks(daily)
    wg.check(daily, "daily weather", "date")

    print()
    print("Every variable the brief asks for, all hourly:")
    print(wg.elevation_comparison(hourly).to_string(index=False))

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

    soil = wg.load_soil(hourly=hourly)
    wg.check(soil, "daily soil (averaged from the hourly readings)", "date")
    soil_profile = wg.soil_hourly_profile(hourly)

    save(daily, "daily_weather.csv")
    save(soil, "daily_soil.csv")
    save(soil_profile, "soil_hourly_profile.csv")
    save(wg.elevation_comparison(hourly, verbose=False), "weather_variables.csv")
    return daily, soil, soil_profile


def step3_gdd(daily, blocks, surveys):
    """Step 3: add up GDD from each block's own planting day."""
    clocks = [c for c in CLOCKS if c in daily.columns]
    gdd = wg.cumulative_gdd(daily, blocks, gdd_cols=tuple(clocks) + ("gdd15",))
    wg.check(gdd, "cumulative GDD (one row per block per day)", "date")
    print("  blocks covered: %d, crop age reaches %d DAT"
          % (gdd.block.nunique(), gdd.DAT.max()))
    print("  mean GDD per day: %.2f (base %g C)" % (daily.gdd10.mean(), config.TBASE))

    cum_cols = tuple("cum_" + c for c in clocks) + ("cum_gdd15",)
    gdd_surveys = wg.gdd_on_survey_days(gdd, surveys, gdd_cols=cum_cols)
    have = gdd_surveys.cum_gdd10.notna().sum()
    print("  survey days matched to a GDD total: %d of %d" % (have, len(gdd_surveys)))

    save(gdd[["zone", "block", "date", "DAT", "Tmid", "gdd10", "cum_gdd10",
              "cum_gdd15"]], "gdd_by_block.csv")
    save(clocks_frame(clocks), "weather_clocks.csv")
    save(gdd_surveys, "gdd_on_survey_days.csv")
    return gdd, gdd_surveys, clocks


CLOCKS = ["days", "gdd10", "gdd10_10m", "gdd_soil", "gdd_dry",
          "gdd_nonstress", "gdd_humid_adj"]


def clocks_frame(clocks):
    """A small table naming each rival clock, for the record."""
    meaning = {
        "days": "one unit per day - uses no weather at all",
        "gdd10": "growing degree days from air temperature at 2 m",
        "gdd10_10m": "growing degree days from air temperature at 10 m",
        "gdd_soil": "degree days from soil temperature",
        "gdd_dry": "heat, but heavy-rain days count for nothing",
        "gdd_nonstress": "heat, but heat-stress days count for nothing",
        "gdd_humid_adj": "heat, reduced on very humid days",
    }
    return pd.DataFrame([{"clock": c, "what it means": meaning.get(c, "")}
                         for c in clocks])


def step4_stages(gdd, gdd_surveys, cats, clocks=None):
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

    # ---- stages 7, 8 and 9: windows, not single days ----
    windows = mp.calibrate_windows(gdd_surveys)
    print()
    print("Stages 7-9 are windows in the sheet, so they get a date RANGE:")
    print(windows.to_string(index=False))
    pred_windows = mp.predict_stage_windows(gdd, windows)
    hits = mp.window_hit_rate(pred_windows, gdd_surveys)
    suspect = int(mp.flag_suspect_window_rows(gdd_surveys)["suspect"].sum())
    print()
    print("Rows recorded before %d DAT, which the sheet's own '75 DAT+' label "
          "rules out: %d (flagged, not deleted)"
          % (config.WINDOW_STAGE_MIN_DAT, suspect))
    print(hits.to_string(index=False))

    # ---- which weather variable actually predicts best? ----
    clock_table = None
    if clocks:
        clock_table = mp.compare_clocks(gdd, scheduled, clocks)
        print()
        print("The brief asks to combine the weather with the prediction.")
        print("So here is one model per weather variable, each tested the same")
        print("fair way (leave one block out):")
        print(clock_table.to_string(index=False))

    flower_onset = mp.flowering_onset(cats["flowers"]) if "flowers" in cats else None
    fruit_onset = (mp.fruit_set_onset(cats["young_fruits"])
                   if "young_fruits" in cats else None)
    if flower_onset is not None:
        print("\nWhen did flowering really start? (from the share of plants flowering)")
        print("  half-flowering day, across blocks: %.1f to %.1f DAT, median %.1f"
              % (flower_onset.half_flowering_DAT.min(),
                 flower_onset.half_flowering_DAT.max(),
                 flower_onset.half_flowering_DAT.median()))

    save(windows, "stage_windows_7_8_9.csv")
    save(pred_windows, "stage_windows_predicted.csv")
    save(hits, "stage_window_hit_rate.csv")
    if clock_table is not None:
        save(clock_table, "which_clock_predicts_best.csv")
    save(thresholds, "stage_gdd_thresholds.csv")
    save(predicted, "stage_dates_predicted.csv")
    save(fitted, "stage_error_fitted.csv")
    save(lobo, "stage_error_leave_one_out.csv")
    save(vs, "model_vs_baseline.csv")
    if flower_onset is not None:
        save(flower_onset, "flowering_onset.csv")
    if fruit_onset is not None:
        save(fruit_onset, "fruitset_onset.csv")
    return (thresholds, predicted, fitted, lobo, vs, flower_onset, fruit_onset,
            windows, pred_windows, hits, clock_table)


def step5_yield(gdd, df, blocks=None, daily_weather=None):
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

    cutoff = daily_weather["date"].max()
    progress = ym.blocks_completed(blocks, cutoff)
    todate = ym.harvested_to_date(daily_y, cutoff)
    print()
    print("How much of that is an actual harvest, and how much is forecast?")
    print(progress.to_string(index=False))
    print()
    print(todate.to_string(index=False))

    save(by_block, "stress_days_by_block.csv")
    save(window, "stress_days_in_window.csv")
    save(by_phase, "stress_days_by_phase.csv")
    save(loss, "yield_loss_by_block.csv")
    save(sens, "yield_loss_sensitivity.csv")
    save(block_yield, "yield_by_block.csv")
    save(summary, "yield_summary.csv")
    save(daily_y, "daily_yield.csv")
    save(farm, "daily_yield_farm_total.csv")
    save(progress, "block_progress_by_end_of_data.csv")
    save(todate, "harvested_to_date.csv")
    return window, loss, block_yield, summary, daily_y, farm, progress, todate


def step6_charts(daily, soil, gdd, thresholds, lobo, vs,
                 flower_onset, fruit_onset, loss, farm, cats, gdd_surveys=None,
                 blocks=None, soil_profile=None, clock_table=None):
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
        plots.soil_day_profile(soil_profile),
        plots.category_spread(cats),
    ]
    if flower_onset is not None and fruit_onset is not None:
        made.append(plots.flowers_and_fruits(flower_onset, fruit_onset))
    if clock_table is not None:
        made.append(plots.clock_comparison(clock_table))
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
    daily, soil, soil_profile = step2_weather()

    print("\n" + "=" * 72, "\nSTEP 3 - GROWING DEGREE DAYS\n", "=" * 72, sep="")
    gdd, gdd_surveys, clocks = step3_gdd(daily, blocks, surveys)

    print("\n" + "=" * 72, "\nSTEP 4 - STAGE DATES\n", "=" * 72, sep="")
    (thresholds, predicted, fitted, lobo, vs, flower_onset, fruit_onset,
     windows, pred_windows, hits, clock_table) = step4_stages(
        gdd, gdd_surveys, cats, clocks)

    print("\n" + "=" * 72, "\nSTEP 5 - STRESS AND YIELD\n", "=" * 72, sep="")
    (window, loss, block_yield, summary, daily_y, farm,
     progress, todate) = step5_yield(gdd, df, blocks, daily)

    print("\n" + "=" * 72, "\nSTEP 6 - CHARTS\n", "=" * 72, sep="")
    step6_charts(daily, soil, gdd, thresholds, lobo, vs,
                 flower_onset, fruit_onset, loss, farm, cats, gdd_surveys, blocks,
                 soil_profile, clock_table)
    print("\nDone.")


if __name__ == "__main__":
    # "python -m src.pipeline test" runs against management's test sheet.
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    if arg.lower() == "test":
        run_all(config.QC_FILE_TEST, tag="test")
    else:
        run_all()
