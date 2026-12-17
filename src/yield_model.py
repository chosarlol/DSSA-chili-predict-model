"""
Step 5, part 2: turning plants and loss into kilograms.

Everything here rests on one number that is NOT in our data: kilograms per
plant. The field sheet has 'Marketable Fruit (Kg)' and 'Cumulative Yield
(Kg/Plant)' columns, but they are completely empty, so the only figure
available is the seed company's planting guide: 1.5 to 1.6 kg per plant.

So the yield numbers are an ESTIMATE built on a published figure, not a
measurement of this farm.
"""

import numpy as np
import pandas as pd

from . import config


def check_measured_yield(df):
    """Look in the field sheet for any harvested-weight numbers.

    We run this and print the answer rather than just assuming, because if the
    farm ever fills these columns in, the whole yield section should switch to
    real data instead of the planting guide.
    """
    hits = {}
    for col in df.columns:
        if "Kg" in col or "kg" in col:
            n = df[col].notna().sum()
            if n:
                hits[col] = int(n)
    return hits


def yield_by_block(loss_table, kg_per_plant=None, plants_per_block=None):
    """Potential and after-loss yield for each block, in kilograms.

    potential kg = plants per block x kg per plant
    actual kg    = potential kg x (1 - loss% / 100)
    """
    kg = config.YIELD_KG_BASE if kg_per_plant is None else kg_per_plant
    plants = config.PLANTS_PER_BLOCK if plants_per_block is None else plants_per_block

    t = loss_table.copy()
    t["plants"] = plants
    t["kg_per_plant"] = kg
    t["potential_kg"] = (plants * kg)
    t["loss_kg"] = (t["potential_kg"] * t["loss_percent"] / 100).round(1)
    t["actual_kg"] = (t["potential_kg"] - t["loss_kg"]).round(1)
    return t


def yield_summary(loss_table):
    """The whole farm in a few rows, for the base and the upper kg/plant case."""
    rows = []
    for label, kg in [("base (1.5 kg/plant)", config.YIELD_KG_BASE),
                      ("upper (1.6 kg/plant)", config.YIELD_KG_UPPER)]:
        t = yield_by_block(loss_table, kg_per_plant=kg)
        rows.append({
            "case": label, "kg_per_plant": kg, "blocks": len(t),
            "plants_total": int(t["plants"].sum()),
            "potential_kg": round(t["potential_kg"].sum(), 1),
            "mean_loss_percent": round(t["loss_percent"].mean(), 2),
            "loss_kg": round(t["loss_kg"].sum(), 1),
            "actual_kg": round(t["actual_kg"].sum(), 1),
        })
    return pd.DataFrame(rows)


def daily_yield(block_yield, first_harvest_dat=75, n_harvests=None,
                harvest_gap_days=14):
    """Spread each block's yield over its picking dates.

    ASSUMPTION: the sheet has columns for 5 harvests but no weights, so we
    split the total evenly between them and space them two weeks apart,
    starting at first harvest. Even spacing is certainly wrong in detail - real
    pickings peak in the middle - but with no weights recorded there is nothing
    to shape the curve with.
    """
    n = config.N_HARVESTS if n_harvests is None else n_harvests
    rows = []
    for _, b in block_yield.iterrows():
        per_pick = b["actual_kg"] / n
        for i in range(n):
            dat = first_harvest_dat + i * harvest_gap_days
            rows.append({
                "block": b["block"], "zone": b["zone"],
                "harvest_no": i + 1,
                "DAT": dat,
                "date": b["planting_date"] + pd.Timedelta(days=dat),
                "kg": round(per_pick, 1),
            })
    out = pd.DataFrame(rows).sort_values(["date", "block"]).reset_index(drop=True)
    out["cumulative_kg"] = out["kg"].cumsum().round(1)
    return out


def farm_daily_total(daily):
    """Add every block's pickings together by calendar date.

    Because the blocks were planted on different dates, their harvests do not
    land on the same days, so the farm total is spread out rather than coming
    in five big spikes.
    """
    out = daily.groupby("date", as_index=False)["kg"].sum()
    out["kg"] = out["kg"].round(1)
    out["cumulative_kg"] = out["kg"].cumsum().round(1)
    return out
