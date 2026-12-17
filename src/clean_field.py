"""
Step 1 and Step 2 for the FIELD sheet: load it, clean it, and split it into
one table per measured category.

Why this file exists: the field sheet is a spreadsheet made for humans. The
headings sit in three stacked rows and one heading covers twenty columns.
Pandas cannot read that directly, so we flatten the three rows into one
clear column name first.

The teacher's rule - "separate into categories for training, do not use the
overall data" - is done by build_category_tables(): each category comes out as
its own tidy table, one row per plant per block.
"""

import csv
import re

import numpy as np
import pandas as pd

from . import config


# ---------------------------------------------------------------------------
# small shared helper
# ---------------------------------------------------------------------------
def check(df, name, date_col=None):
    """Print a short check after a load or a cleaning step.

    Prints how many rows and columns we have, the date range if there is a
    date column, and how many empty cells there are. This is the 'did that do
    what I expected?' print the brief asks for.
    """
    print("CHECK %s: %d rows, %d columns" % (name, len(df), df.shape[1]))
    if date_col is not None and date_col in df.columns:
        print("  dates: %s  to  %s" % (df[date_col].min(), df[date_col].max()))
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if len(missing) == 0:
        print("  missing values: none")
    elif len(missing) <= 8:
        print("  missing values:", {k: int(v) for k, v in missing.items()})
    else:
        print("  missing values: %d empty cells in %d columns"
              % (int(missing.sum()), len(missing)))


def to_date(col):
    """Turn a column of text like '4/7/26' into real dates.

    dayfirst=True because the sheet is written day/month/year.
    errors='coerce' turns anything unreadable into an empty date instead of
    crashing, so we can count the bad ones afterwards.
    """
    return pd.to_datetime(col, dayfirst=True, format="mixed", errors="coerce")


def to_number(col):
    """Turn a column of text into numbers, blanking anything that is not one."""
    return pd.to_numeric(col, errors="coerce")


# ---------------------------------------------------------------------------
# loading the sheet
# ---------------------------------------------------------------------------
def read_sheet_grid(path, sheet=None):
    """Read the field sheet into a plain grid of text, from .csv OR .xlsx.

    The farm sends this sheet sometimes as a CSV export and sometimes as the
    original Excel file, so we accept both and hand back the same thing: a list
    of rows, every row the same length, every cell a string.

    For Excel we ask openpyxl for values rather than formulas, so a cell that
    holds a calculation gives us its result.
    """
    if str(path).lower().endswith((".xlsx", ".xlsm")):
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        # Use the named sheet, else the one holding the raw data, else the first.
        if sheet is not None:
            ws = wb[sheet]
        else:
            named = [n for n in wb.sheetnames if "raw" in n.lower()]
            ws = wb[named[0]] if named else wb.worksheets[0]
        rows = []
        for r in ws.iter_rows(values_only=True):
            rows.append(["" if c is None else str(c).strip() for c in r])
        wb.close()
    else:
        # latin1 because the sheet contains Windows curly quotes and dashes.
        rows = list(csv.reader(open(path, encoding="latin1", newline="")))

    # Rows are ragged - pad them all to the same width.
    n_cols = max(len(r) for r in rows)
    return [list(r) + [""] * (n_cols - len(r)) for r in rows]


def load_qc_sheet(path=None):
    """Read the field QC sheet and give back one wide table.

    The sheet's headings are in rows 4, 5 and 6 (counting from 1):
      row 4 = which growth stage, e.g. 'Stage 3_'
      row 5 = what was measured,  e.g. 'Plant Height (cm)'
      row 6 = which plant,        e.g. 'P#1'
    A heading is written once and then left blank across the columns it covers,
    so we carry the last value forward ("forward fill") to fill those blanks.

    The result has column names like 'S3|Plant Height (cm)|P#1'.
    """
    path = path or config.QC_FILE
    raw = read_sheet_grid(path)
    n_cols = len(raw[0])

    stage_row, param_row, plant_row = raw[3], raw[4], raw[5]

    names = []
    stage_no = None       # the stage number we are currently inside
    last_param = ""
    in_stage_block = True  # becomes False once we pass the 'Other' marker
    for i in range(n_cols):
        top = stage_row[i].strip()

        # 'Stage 7_' etc. marks the start of a new stage.
        m = re.match(r"^Stage\s+(\d+)", top)
        if m:
            stage_no = int(m.group(1))
        # 'Other' marks the end of the stage structure - the columns after it
        # are the sheet's own helper columns, not part of any stage.
        if top.lower().startswith("other"):
            in_stage_block = False

        param = param_row[i].strip() or last_param
        last_param = param
        plant = plant_row[i].strip()

        if stage_no is not None and in_stage_block:
            prefix = "S%d" % stage_no
        else:
            prefix = "X"          # outside the stages
        parts = [p.replace("\n", " ").strip() for p in (prefix, param, plant) if p]
        names.append("|".join(parts))

    # Make duplicate names unique so pandas does not complain.
    seen, unique = {}, []
    for nm in names:
        if nm in seen:
            seen[nm] += 1
            unique.append("%s#%d" % (nm, seen[nm]))
        else:
            seen[nm] = 0
            unique.append(nm)

    # The real data starts at row 7 (index 6). Blank cells become None.
    data = [[c.strip() or None for c in r] for r in raw[6:]]
    df = pd.DataFrame(data, columns=unique)

    # The first four columns are the block's identity, not a measurement.
    df = df.rename(columns={df.columns[0]: "plant_batch",
                            df.columns[1]: "zone",
                            df.columns[2]: "block",
                            df.columns[3]: "planting_date_raw"})
    return df


def build_block_table(df):
    """One row per block: who it is, when it was planted, when each stage was
    recorded.

    The stage date sits in the column that carries the 'Stage N_' marker, so we
    pick the first column whose name starts with 'SN|' and has no plant id.
    """
    # Zone is written once at the top of each group of blocks and left blank
    # below, so carry it forward to fill the blanks.
    out = pd.DataFrame({
        "zone":  df["zone"].ffill(),
        "block": df["block"],
        "planting_date": to_date(df["planting_date_raw"]),
    })

    # the date column for each stage is the stage's own marker column
    for stage_no in config.STAGES:
        cols = [c for c in df.columns if c.startswith("S%d|" % stage_no)]
        if not cols:
            continue
        out["stage%d_date" % stage_no] = to_date(df[cols[0]])

    # keep only real block rows
    out = out[out["block"].notna()].copy()
    out["block"] = out["block"].str.strip()

    # DAT of each recorded stage date = that date minus the planting date
    for stage_no in config.STAGES:
        col = "stage%d_date" % stage_no
        if col in out.columns:
            out["stage%d_DAT" % stage_no] = (out[col] - out["planting_date"]).dt.days

    return out.reset_index(drop=True)


def build_survey_table(blocks):
    """Turn the one-row-per-block table into one row per block per stage.

    This long shape is what the GDD model needs: for every (block, stage) we
    want the date it was recorded and the crop age in days.
    """
    rows = []
    for _, r in blocks.iterrows():
        if pd.isna(r["planting_date"]):
            continue
        for stage_no, (stage_name, sched) in config.STAGES.items():
            col = "stage%d_date" % stage_no
            if col not in blocks.columns or pd.isna(r[col]):
                continue
            rows.append({
                "zone": r["zone"], "block": r["block"],
                "planting_date": r["planting_date"],
                "stage_no": stage_no, "stage": stage_name,
                "scheduled_DAT": sched,
                "survey_date": r[col],
                "DAT": (r[col] - r["planting_date"]).days,
            })
    return pd.DataFrame(rows).sort_values(["block", "stage_no"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# the teacher's rule: one table per category
# ---------------------------------------------------------------------------
# category name -> (stage number, the text that identifies the measurement)
CATEGORY_SPECS = {
    "vigor":          (3, "Plant Vigor Score"),
    "height":         (3, "Plant Height"),
    "canopy_A":       (3, "Canopy Diameter (cm) A"),
    "canopy_B":       (3, "Canopy Diameter (cm) B"),
    "branching":      (3, "Branching"),
    "flowers":        (4, "Plant Flowering"),
    "young_fruits":   (5, "Young/Developing Fruits"),
    "fruit_length":   (6, "Fruit Length"),
    "fruit_diameter": (6, "Fruit Diameter"),
}


def build_category_tables(df, blocks):
    """Make one tidy table per measured category.

    Each table is one row per plant per block, with the block's planting date
    and the crop age, so every category can be fitted on its own. This is the
    teacher's instruction: train per category, not on the overall sheet.
    """
    tables = {}
    for name, (stage_no, needle) in CATEGORY_SPECS.items():
        prefix = "S%d|" % stage_no
        cols = [c for c in df.columns
                if c.startswith(prefix) and needle.lower() in c.lower()
                and c.count("|") >= 2 and c.rsplit("|", 1)[1]]
        if not cols:
            continue

        # go from 20 wide columns to one row per plant
        long = df[["block"]].join(df[cols]).melt(
            id_vars="block", var_name="column", value_name="value")
        long["plant"] = long["column"].str.rsplit("|", n=1).str[1]
        long["value"] = to_number(long["value"])
        long = long[long["block"].notna()].copy()
        long["block"] = long["block"].str.strip()
        long = long.drop(columns="column")

        # attach the block's planting date and the stage's recorded date
        keep = ["block", "planting_date"]
        date_col = "stage%d_date" % stage_no
        if date_col in blocks.columns:
            keep.append(date_col)
        long = long.merge(blocks[keep], on="block", how="left")
        if date_col in long.columns:
            long = long.rename(columns={date_col: "survey_date"})
            long["DAT"] = (long["survey_date"] - long["planting_date"]).dt.days

        long["category"] = name
        long["stage_no"] = stage_no
        tables[name] = long.dropna(subset=["value"]).reset_index(drop=True)

    # Canopy A and B are two measurements of the same thing (widest direction
    # and the one across it), so also give their average as one category.
    if "canopy_A" in tables and "canopy_B" in tables:
        a = tables["canopy_A"].copy()
        b = tables["canopy_B"].copy()
        a["plant_no"] = a["plant"].str.extract(r"(\d+)")
        b["plant_no"] = b["plant"].str.extract(r"(\d+)")
        merged = a.merge(b[["block", "plant_no", "value"]],
                         on=["block", "plant_no"], suffixes=("_A", "_B"))
        merged["value"] = (merged["value_A"] + merged["value_B"]) / 2
        merged["category"] = "canopy"
        tables["canopy"] = merged.drop(columns=["value_A", "value_B", "plant"]).rename(
            columns={"plant_no": "plant"}).reset_index(drop=True)

    return tables
