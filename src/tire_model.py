"""
Tire-degradation and pit-window model (stage 5).

Pipeline, one step per function so each can be explained on its own:

    load_race_laps()  ->  clean_laps()  ->  fuel_correct()  ->  (model, next session)

Data source: FastF1 `session.laps`, i.e. F1's official live-timing feed,
one row per lap per driver, plus the session weather feed for track
temperature.

Run:
    venv/bin/python src/tire_model.py scan     # one summary row per 2026 race
"""

import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import fastf1  # noqa: E402
from data_pipeline import DATA_DIR  # noqa: E402  (also enables the FastF1 cache)

YEAR = 2026
SLICKS = ["SOFT", "MEDIUM", "HARD"]

# ── Modelling assumptions (stated once, used everywhere) ──────────────────────
FUEL_EFFECT_S_PER_LAP = 0.06   # lap-time gain per lap from burning fuel (rule of thumb)
OUTLIER_PCT = 1.07             # drop laps slower than 107% of the driver's stint median
MIN_STINT_LAPS = 6             # need at least this many clean laps to fit a slope


# ── 1. Load ──────────────────────────────────────────────────────────────────
def load_race_laps(gp: str, year: int = YEAR) -> pd.DataFrame:
    """Return one row per lap per driver for a race, with track temperature.

    Columns kept: Driver, Team, LapNumber, LapTime_s, Stint, Compound,
    TyreLife, PitIn, PitOut, TrackStatus, Deleted, IsAccurate, TrackTemp,
    Rainfall, plus GrandPrix / Year labels.
    """
    session = fastf1.get_session(year, gp, "R")
    session.load(laps=True, telemetry=False, weather=True, messages=True)
    laps = session.laps

    df = pd.DataFrame({
        "Driver": laps["Driver"],
        "Team": laps["Team"],
        "LapNumber": laps["LapNumber"].astype(int),
        "LapTime_s": laps["LapTime"].dt.total_seconds(),
        "Stint": laps["Stint"],
        "Compound": laps["Compound"],
        "TyreLife": laps["TyreLife"],
        "PitIn": laps["PitInTime"].notna(),
        "PitOut": laps["PitOutTime"].notna(),
        "TrackStatus": laps["TrackStatus"].astype(str),
        "Deleted": laps["Deleted"].fillna(False).astype(bool),
        "IsAccurate": laps["IsAccurate"].fillna(False).astype(bool),
        "LapStart": laps["LapStartTime"],
    })

    # Attach the weather reading nearest to each lap's start (same idea as
    # the telemetry fusion in data_pipeline.py, just one row per lap).
    wx = (session.weather_data[["Time", "TrackTemp", "AirTemp", "Rainfall"]]
          .sort_values("Time"))
    df = df.dropna(subset=["LapStart"]).sort_values("LapStart")
    df = pd.merge_asof(df, wx, left_on="LapStart", right_on="Time",
                       direction="nearest").drop(columns=["Time", "LapStart"])

    df.insert(0, "GrandPrix", session.event["EventName"])
    df.insert(1, "Year", year)
    df.attrs["total_laps"] = int(laps["LapNumber"].max())
    return df.sort_values(["Driver", "LapNumber"]).reset_index(drop=True)


# ── 2. Clean ─────────────────────────────────────────────────────────────────
def clean_laps(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only representative green-flag racing laps on slick tires.

    Returns (clean_laps, log) where log lists every rule and how many laps
    it removed, so nothing disappears silently.
    """
    log = []
    df = df.copy()

    def drop(mask, reason):
        nonlocal df
        log.append((reason, int(mask.sum())))
        df = df[~mask]

    log.append(("Laps loaded", len(df)))
    drop(df["LapTime_s"].isna(), "No lap time recorded")
    drop(df["LapNumber"] == 1, "Lap 1 (standing start)")
    drop(df["PitIn"] | df["PitOut"], "Pit in-lap or out-lap")

    # Track status "1" = green flag for the whole lap. Anything else
    # (yellow, safety car, VSC, red flag) is not normal racing. The lap after
    # a neutralisation is also dropped: the field is bunched up and tires cold.
    not_green = df["TrackStatus"] != "1"
    prev_not_green = (not_green.groupby(df["Driver"]).shift(1)
                      .astype("boolean").fillna(False).astype(bool))
    drop(not_green, "Yellow / safety car / VSC / red flag")
    drop(prev_not_green.loc[df.index], "Lap right after a neutralisation")

    drop(df["Deleted"], "Lap deleted by stewards")
    drop(df["Rainfall"].astype(bool), "Rain falling")
    drop(~df["Compound"].isin(SLICKS), "Not a dry (slick) tire")
    drop(df["TyreLife"].isna(), "Tire age unknown")

    # Outliers: traffic, mistakes, battles. Compare each lap with the median
    # of the same driver's same stint.
    stint_median = df.groupby(["Driver", "Stint"])["LapTime_s"].transform("median")
    drop(df["LapTime_s"] > OUTLIER_PCT * stint_median,
         f"Outlier (>{(OUTLIER_PCT - 1) * 100:.0f}% slower than stint median)")

    stint_n = df.groupby(["Driver", "Stint"])["LapTime_s"].transform("size")
    drop(stint_n < MIN_STINT_LAPS, f"Stint shorter than {MIN_STINT_LAPS} clean laps")

    log.append(("Clean laps kept", len(df)))
    return df.reset_index(drop=True), pd.DataFrame(log, columns=["Step", "Laps"])


# ── 3. Fuel correction ───────────────────────────────────────────────────────
def fuel_correct(df: pd.DataFrame, s_per_lap: float = FUEL_EFFECT_S_PER_LAP) -> pd.DataFrame:
    """Add back the time the car gained by burning fuel.

    A car gets ~s_per_lap faster every lap as fuel burns off. Without this,
    tire wear (which makes laps slower) is partly hidden by fuel burn (which
    makes laps faster). After correction every lap is expressed "as if at
    lap-1 fuel load", so what's left is mostly the tire.
    """
    df = df.copy()
    df["LapTime_fc"] = df["LapTime_s"] + s_per_lap * (df["LapNumber"] - 1)
    return df


# ── Season scan: which races are usable? ─────────────────────────────────────
def scan_season(year: int = YEAR) -> pd.DataFrame:
    sched = fastf1.get_event_schedule(year, include_testing=False)
    done = sched[sched["EventDate"] < pd.Timestamp.now()]
    rows = []
    for _, ev in done.iterrows():
        name = ev["EventName"]
        try:
            raw = load_race_laps(name, year)
            clean, log = clean_laps(raw)
        except Exception as exc:  # keep scanning if one race fails to load
            print(f"  !! {name}: {exc}")
            continue
        counts = clean["Compound"].value_counts()
        stints = clean.groupby("Compound")[["Driver", "Stint"]].apply(
            lambda g: len(g.drop_duplicates()))
        rows.append({
            "Round": int(ev["RoundNumber"]),
            "Race": name,
            "RaceLaps": raw.attrs["total_laps"],
            "RainLaps": int(raw["Rainfall"].astype(bool).sum()),
            "NonGreenLaps": int((raw["TrackStatus"] != "1").sum()),
            "CleanLaps": len(clean),
            **{f"{c[0]}_laps": int(counts.get(c, 0)) for c in SLICKS},
            **{f"{c[0]}_stints": int(stints.get(c, 0)) for c in SLICKS},
            "TrackTempC": round(clean["TrackTemp"].mean(), 1) if len(clean) else np.nan,
        })
        print(f"  {name}: {len(clean)} clean laps")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "scan"
    if cmd == "scan":
        out = scan_season()
        path = DATA_DIR / f"season_scan_{YEAR}.csv"
        out.to_csv(path, index=False)
        print("\n" + out.to_string(index=False))
        print(f"\nSaved → {path}")
