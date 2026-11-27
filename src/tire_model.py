"""
Tire-degradation and pit-window model (stage 5).

Pipeline, one step per function so each can be explained on its own:

    load_race_laps()  ->  clean_laps()  ->  fuel_correct()  ->  (model, next session)

Data source: OpenF1 (https://openf1.org), a free, open API that republishes
F1's official live-timing data. Historical sessions need no account or key.
(FastF1, used by data_pipeline.py, has required a paid F1TV login since
October 2026, so this model uses OpenF1 to stay reproducible for anyone.)

Each race needs 6 requests (laps, stints, pit, race control, weather,
drivers). Responses are saved under .cache/openf1/ so a race is only
downloaded once.

Run:
    venv/bin/python src/tire_model.py scan     # one summary row per 2026 race
"""

import json
import pathlib
import re
import sys
import time

import numpy as np
import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CACHE_DIR = ROOT / ".cache" / "openf1"
DATA_DIR.mkdir(exist_ok=True)
CACHE_DIR.mkdir(parents=True, exist_ok=True)

API = "https://api.openf1.org/v1"
YEAR = 2026
SLICKS = ["SOFT", "MEDIUM", "HARD"]

# Races used for the model, picked from `scan` output (data/season_scan_2026.csv).
# Rule: dry, all three slick compounds raced in several stints, few safety-car
# laps, and a spread of track temperatures. Full reasoning and the rejected
# races: docs/tire_model_explained.md, "Which races and why".
RACES = {
    11342: "Budapest",    # headline race: fewest SC/VSC laps, 18/19/28 S/M/H stints, 50 °C
    11307: "Barcelona",   # high-wear track, 9/18/35 stints, 50 °C
    11396: "Austin",      # most soft stints (23), cooler track, 36 °C
    11234: "Melbourne",   # season opener, 8/18/21 stints, 36 °C
}

# ── Modelling assumptions (stated once, used everywhere) ──────────────────────
FUEL_EFFECT_S_PER_LAP = 0.06   # lap-time gain per lap from burning fuel (rule of thumb)
OUTLIER_PCT = 1.07             # drop laps slower than 107% of the driver's stint median
MIN_STINT_LAPS = 6             # need at least this many clean laps to fit a slope


# ── 0. Download (with a local cache) ─────────────────────────────────────────
def fetch(endpoint: str, **params) -> pd.DataFrame:
    """GET one OpenF1 endpoint as a DataFrame, cached on disk as JSON."""
    query = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
    path = CACHE_DIR / f"{endpoint}__{query.replace('&', '_').replace('=', '-')}.json"
    if not path.exists():
        url = f"{API}/{endpoint}?{query}"
        for attempt in range(5):
            resp = requests.get(url, timeout=60)
            if resp.status_code == 429 and attempt < 4:   # rate limited: wait, retry
                time.sleep(10 * (attempt + 1))
                continue
            resp.raise_for_status()
            body = resp.content
            break
        path.write_bytes(body)
        time.sleep(2.1)   # stay under the free tier's ~30 requests/minute
    return pd.DataFrame(json.loads(path.read_text()))


def race_sessions(year: int = YEAR) -> pd.DataFrame:
    """All completed Grand Prix races of a season (no sprints)."""
    s = fetch("sessions", year=year, session_name="Race")
    s = s[~s["is_cancelled"].fillna(False).astype(bool)]
    s["date_start"] = pd.to_datetime(s["date_start"], format="ISO8601")
    s = s[s["date_start"] < pd.Timestamp.now(tz="UTC")]
    return s.sort_values("date_start").reset_index(drop=True)


# ── Helpers for race-control messages ────────────────────────────────────────
def neutralised_periods(rc: pd.DataFrame) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Time windows when the race was neutralised (safety car, VSC, red flag).

    Built from race-control messages: a window opens on "SAFETY CAR DEPLOYED",
    "VSC DEPLOYED" or a red flag, and closes on the matching
    "...IN THIS LAP" / "VSC ENDING" message or the green flag after a red.
    """
    periods, opened = [], None
    for _, m in rc.sort_values("date").iterrows():
        msg = str(m["message"]).upper()
        flag = str(m.get("flag") or "").upper()
        starts = ("SAFETY CAR DEPLOYED" in msg or "VSC DEPLOYED" in msg
                  or flag == "RED")
        ends = ("IN THIS LAP" in msg or "VSC ENDING" in msg
                or (flag == "GREEN" and opened is not None))
        if starts and opened is None:
            opened = m["date"]
        elif ends and opened is not None:
            periods.append((opened, m["date"]))
            opened = None
    if opened is not None:                      # race ended under SC
        periods.append((opened, rc["date"].max()))
    return periods


def deleted_laps(rc: pd.DataFrame) -> set[tuple[int, int]]:
    """(driver_number, lap_number) pairs the stewards deleted.

    Messages look like: "CAR 1 (VER) TIME 1:22.345 DELETED - TRACK LIMITS AT
    TURN 4 LAP 23 15:04:12".
    """
    out = set()
    for msg in rc["message"].astype(str):
        m = re.search(r"CAR (\d+).*DELETED.*LAP (\d+)", msg.upper())
        if m and "REINSTATED" not in msg.upper():
            out.add((int(m.group(1)), int(m.group(2))))
    return out


# ── 1. Load ──────────────────────────────────────────────────────────────────
def load_race_laps(session_key: int) -> pd.DataFrame:
    """Return one row per lap per driver for a race.

    Columns: GrandPrix, Year, Driver, Team, DriverNumber, LapNumber,
    LapTime_s, Stint, Compound, TyreLife, PitIn, PitOut, Neutralised,
    Deleted, TrackTemp, AirTemp, Rainfall.
    """
    sess = fetch("sessions", session_key=session_key).iloc[0]
    laps = fetch("laps", session_key=session_key)
    stints = fetch("stints", session_key=session_key)
    rc = fetch("race_control", session_key=session_key)
    wx = fetch("weather", session_key=session_key)
    drivers = fetch("drivers", session_key=session_key)

    for d in (laps, rc, wx):
        d["date"] = pd.to_datetime(d["date_start" if d is laps else "date"],
                                   format="ISO8601", utc=True)

    df = laps[["driver_number", "lap_number", "lap_duration",
               "is_pit_out_lap", "date"]].copy()
    df.columns = ["DriverNumber", "LapNumber", "LapTime_s", "PitOut", "LapStart"]

    # Tires: each stint covers laps lap_start..lap_end on one compound.
    # Tire age on a lap = age when fitted + laps run on it so far (first lap = 1).
    st = stints.dropna(subset=["lap_start"]).sort_values("lap_start")
    df = pd.merge_asof(df.sort_values("LapNumber"), st[
        ["driver_number", "lap_start", "lap_end", "stint_number", "compound",
         "tyre_age_at_start"]],
        left_on="LapNumber", right_on="lap_start",
        left_by="DriverNumber", right_by="driver_number", direction="backward")
    df["TyreLife"] = df["tyre_age_at_start"] + df["LapNumber"] - df["lap_start"] + 1
    last_stint = df.groupby("DriverNumber")["stint_number"].transform("max")
    df["PitIn"] = (df["LapNumber"] == df["lap_end"]) & (df["stint_number"] < last_stint)
    df = df.rename(columns={"stint_number": "Stint", "compound": "Compound"})

    # Race control → was the lap neutralised, was it deleted?
    periods = neutralised_periods(rc)
    lap_end = df["LapStart"] + pd.to_timedelta(df["LapTime_s"].fillna(200), unit="s")
    df["Neutralised"] = False
    for a, b in periods:
        df["Neutralised"] |= (df["LapStart"] < b) & (lap_end > a)
    dels = deleted_laps(rc)
    df["Deleted"] = [(d, l) in dels for d, l in zip(df["DriverNumber"], df["LapNumber"])]

    # Weather: nearest reading to each lap's start (same fusion idea as
    # data_pipeline.py, one row per lap instead of per telemetry sample).
    wx = wx.sort_values("date")[["date", "track_temperature", "air_temperature", "rainfall"]]
    df = df.dropna(subset=["LapStart"]).sort_values("LapStart")
    df = pd.merge_asof(df, wx, left_on="LapStart", right_on="date", direction="nearest")
    df = df.rename(columns={"track_temperature": "TrackTemp",
                            "air_temperature": "AirTemp", "rainfall": "Rainfall"})

    names = drivers.drop_duplicates("driver_number").set_index("driver_number")
    df["Driver"] = df["DriverNumber"].map(names["name_acronym"])
    df["Team"] = df["DriverNumber"].map(names["team_name"])
    df["GrandPrix"] = sess["location"]
    df["Year"] = int(sess["year"])
    df["PitOut"] = df["PitOut"].fillna(False).astype(bool)

    cols = ["GrandPrix", "Year", "Driver", "Team", "DriverNumber", "LapNumber",
            "LapTime_s", "Stint", "Compound", "TyreLife", "PitIn", "PitOut",
            "Neutralised", "Deleted", "TrackTemp", "AirTemp", "Rainfall", "LapStart"]
    out = df[cols].sort_values(["Driver", "LapNumber"]).reset_index(drop=True)
    out.attrs["total_laps"] = int(laps["lap_number"].max())
    return out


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
        mask = mask.reindex(df.index).astype("boolean").fillna(False).astype(bool)
        log.append((reason, int(mask.sum())))
        df = df[~mask]

    log.append(("Laps loaded", len(df)))
    drop(df["LapTime_s"].isna(), "No lap time recorded")
    drop(df["LapNumber"] == 1, "Lap 1 (standing start)")
    drop(df["PitIn"] | df["PitOut"], "Pit in-lap or out-lap")

    # Safety car / VSC / red flag: not normal racing. The lap after is also
    # dropped: the field is bunched up and the tires have cooled.
    prev_neut = df.groupby("Driver")["Neutralised"].shift(1)
    drop(df["Neutralised"], "Safety car / VSC / red flag")
    drop(prev_neut, "Lap right after a neutralisation")

    drop(df["Deleted"], "Lap deleted by stewards")
    drop(df["Rainfall"].fillna(0).astype(bool), "Rain falling")
    drop(~df["Compound"].isin(SLICKS), "Not a dry (slick) tire")
    drop(df["TyreLife"].isna(), "Tire age unknown")

    # Outliers: traffic, mistakes, battles, local yellow flags. Compare each
    # lap with the median of the same driver's same stint.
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
    rows = []
    for _, s in race_sessions(year).iterrows():
        key, name = int(s["session_key"]), s["location"]
        try:
            raw = load_race_laps(key)
            clean, _ = clean_laps(raw)
        except Exception as exc:  # keep scanning if one race fails to load
            print(f"  !! {name}: {exc}")
            continue
        counts = clean["Compound"].value_counts()
        stints = clean.drop_duplicates(["Driver", "Stint"])["Compound"].value_counts()
        rows.append({
            "SessionKey": key,
            "Race": name,
            "RaceLaps": raw.attrs["total_laps"],
            "RainLaps": int(raw["Rainfall"].fillna(0).astype(bool).sum()),
            "NeutralisedLaps": int(raw["Neutralised"].sum()),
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
