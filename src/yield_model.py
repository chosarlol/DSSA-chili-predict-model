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
    # NOTE ON THE NAME. This is what the block would yield over a COMPLETE
    # 150-day cycle, minus the assumed weather loss. It is a projection, not a
    # harvest: most blocks had not finished their cycle when the data ends, so
    # calling it "actual" would be wrong. harvested_to_date() below gives the
    # part that had actually been picked.
    t["projected_kg"] = (t["potential_kg"] - t["loss_kg"]).round(1)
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
            "projected_kg": round(t["projected_kg"].sum(), 1),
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
        per_pick = b["projected_kg"] / n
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


def harvested_to_date(daily, cutoff):
    """Split the projected pickings into what had happened and what had not.

    The blocks were planted between July and October, so by the time the data
    ends most of them are only part-way through their picking season. This
    function makes that explicit instead of letting one total imply the whole
    crop is in.

    cutoff is normally the last day of real weather.
    """
    cutoff = pd.Timestamp(cutoff)
    done = daily[daily["date"] <= cutoff]
    todo = daily[daily["date"] > cutoff]
    total = daily["kg"].sum()
    return pd.DataFrame([{
        "cutoff": cutoff.date(),
        "pickings_total": len(daily),
        "pickings_done": len(done),
        "pickings_still_to_come": len(todo),
        "harvested_by_cutoff_kg": round(done["kg"].sum(), 1),
        "still_to_come_kg": round(todo["kg"].sum(), 1),
        "projected_total_kg": round(total, 1),
        "percent_already_harvested": round(100 * done["kg"].sum() / total, 1) if total else None,
        "last_picking_date": daily["date"].max().date(),
    }])


def blocks_completed(blocks, cutoff, cycle_dat=None):
    """How many blocks had reached each milestone by the cutoff date.

    This is the evidence behind the warning above: if only a fifth of the
    blocks have finished, a full-season total is mostly forecast.
    """
    cycle_dat = config.CYCLE_END_DAT if cycle_dat is None else cycle_dat
    cutoff = pd.Timestamp(cutoff)
    b = blocks.dropna(subset=["planting_date"])
    rows = []
    for label, dat in [("first harvest", 75), ("3rd picking", 103),
                       ("last picking", 131), ("end of cycle", cycle_dat)]:
        reached = int((b["planting_date"] + pd.Timedelta(days=dat) <= cutoff).sum())
        rows.append({"milestone": "%s (%d DAT)" % (label, dat),
                     "blocks_reached": reached, "of_blocks": len(b),
                     "percent": round(100 * reached / len(b), 1)})
    return pd.DataFrame(rows)
