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
    venv/bin/python src/tire_model.py model    # fit wear rates, pit windows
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
FUEL_EFFECT_S_PER_LAP = 0.06   # rule of thumb; used only if the data can't pin it down
MAX_TREND_RANGE = 0.04         # ...i.e. if the data's 95% range is wider than this (s/lap)
OUTLIER_PCT = 1.07             # drop laps slower than 107% of the driver's stint median
MIN_STINT_LAPS = 6             # need at least this many clean laps to fit a slope
CLEAN_AIR_GAP_S = 1.5          # drop laps run less than this many seconds behind another car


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
    AfterNeutralised, Deleted, GapAhead_s, TrackTemp, AirTemp, Rainfall.
    """
    sess = fetch("sessions", session_key=session_key).iloc[0]
    laps = fetch("laps", session_key=session_key)
    stints = fetch("stints", session_key=session_key)
    rc = fetch("race_control", session_key=session_key)
    wx = fetch("weather", session_key=session_key)
    drivers = fetch("drivers", session_key=session_key)
    iv = fetch("intervals", session_key=session_key)

    for d in (laps, rc, wx, iv):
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
    df = df.sort_values(["DriverNumber", "LapNumber"])
    df["AfterNeutralised"] = (df.groupby("DriverNumber")["Neutralised"].shift(1)
                              .astype("boolean").fillna(False).astype(bool))
    dels = deleted_laps(rc)
    df["Deleted"] = [(d, l) in dels for d, l in zip(df["DriverNumber"], df["LapNumber"])]

    # Weather: nearest reading to each lap's start (same fusion idea as
    # data_pipeline.py, one row per lap instead of per telemetry sample).
    wx = wx.sort_values("date")[["date", "track_temperature", "air_temperature", "rainfall"]]
    df = df.dropna(subset=["LapStart"]).sort_values("LapStart")
    df = pd.merge_asof(df, wx, left_on="LapStart", right_on="date", direction="nearest")
    df = df.rename(columns={"track_temperature": "TrackTemp",
                            "air_temperature": "AirTemp", "rainfall": "Rainfall"})

    # Traffic: median gap to the car ahead during the lap (OpenF1 samples it
    # every few seconds). The leader has no car ahead -> treated as clean air.
    # Lapped cars report text like "+1 LAP" -> unknown (NaN), kept.
    iv = iv.copy()
    iv["gap"] = pd.to_numeric(iv["interval"], errors="coerce")
    iv.loc[pd.to_numeric(iv["gap_to_leader"], errors="coerce") == 0, "gap"] = np.inf
    iv = iv.dropna(subset=["date"]).sort_values("date")
    tagged = pd.merge_asof(iv[["date", "driver_number", "gap"]],
                           df[["LapStart", "DriverNumber", "LapNumber"]].sort_values("LapStart"),
                           left_on="date", right_on="LapStart",
                           left_by="driver_number", right_by="DriverNumber",
                           direction="backward")
    gap = tagged.groupby(["driver_number", "LapNumber"])["gap"].median()
    df["GapAhead_s"] = [gap.get((d, l), np.nan) for d, l in zip(df["DriverNumber"], df["LapNumber"])]

    names = drivers.drop_duplicates("driver_number").set_index("driver_number")
    df["Driver"] = df["DriverNumber"].map(names["name_acronym"])
    df["Team"] = df["DriverNumber"].map(names["team_name"])
    df["GrandPrix"] = sess["location"]
    df["Year"] = int(sess["year"])
    df["PitOut"] = df["PitOut"].fillna(False).astype(bool)

    cols = ["GrandPrix", "Year", "Driver", "Team", "DriverNumber", "LapNumber",
            "LapTime_s", "Stint", "Compound", "TyreLife", "PitIn", "PitOut",
            "Neutralised", "AfterNeutralised", "Deleted", "GapAhead_s", "TrackTemp", "AirTemp", "Rainfall", "LapStart"]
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
    drop(df["Neutralised"], "Safety car / VSC / red flag")
    drop(df["AfterNeutralised"], "Lap right after a neutralisation")

    drop(df["Deleted"], "Lap deleted by stewards")
    drop(df["Rainfall"].fillna(0).astype(bool), "Rain falling")
    drop(~df["Compound"].isin(SLICKS), "Not a dry (slick) tire")
    drop(df["TyreLife"].isna(), "Tire age unknown")

    # Dirty air: a car stuck close behind another runs at *that* car's pace,
    # so its lap time says little about its own tires. Teams analyse
    # clean-air laps for the same reason.
    drop(df["GapAhead_s"] < CLEAN_AIR_GAP_S,
         f"In traffic (<{CLEAN_AIR_GAP_S} s behind the car ahead)")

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


# ── 4. Prepare one race end to end ───────────────────────────────────────────
def _race_trend_fit(clean: pd.DataFrame) -> float:
    """One regression on raw lap times, with one level per *driver*:

        lap time = driver level + compound offset + wear(compound) × tire age
                   − trend × race lap number

    Within a stint, tire age and race lap rise together, so they can't be
    told apart there. A pit stop resets tire age to zero but the race lap
    count keeps going, so comparing a driver's stints before and after a
    stop is what separates the two.
    """
    X = pd.get_dummies(clean["Driver"], dtype=float)
    for comp in SLICKS:
        is_c = (clean["Compound"] == comp).astype(float)
        if comp != "MEDIUM":
            X["off_" + comp] = is_c
        X["age_" + comp] = clean["TyreLife"] * is_c
    X["lap"] = clean["LapNumber"].astype(float)
    b, *_ = np.linalg.lstsq(X.to_numpy(), clean["LapTime_s"].to_numpy(), rcond=None)
    return -float(b[-1])


def estimate_race_trend(clean: pd.DataFrame, n_boot: int = 300, seed: int = 0) -> dict:
    """How much faster laps get per race lap (fuel burn + track rubbering in).

    Both effects hide tire wear inside a stint, so it's their *sum* we need
    to add back, and the data can estimate that sum (see _race_trend_fit).
    Range: resample whole drivers 300 times. If the range is too wide
    (e.g. safety cars broke up the race), fall back to the rule of thumb.
    """
    rng = np.random.default_rng(seed)
    drivers = clean["Driver"].unique()
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(drivers, len(drivers))
        d = pd.concat([clean[clean["Driver"] == x].assign(Driver=f"{x}_{i}")
                       for i, x in enumerate(pick)])
        boots.append(_race_trend_fit(d))
    est, lo, hi = _race_trend_fit(clean), *np.percentile(boots, [2.5, 97.5])
    if hi - lo > MAX_TREND_RANGE:
        return {"Trend": FUEL_EFFECT_S_PER_LAP, "Trend_low": FUEL_EFFECT_S_PER_LAP - 0.03,
                "Trend_high": FUEL_EFFECT_S_PER_LAP + 0.03, "TrendSource": "rule of thumb",
                "DataTrend": est, "DataTrend_low": lo, "DataTrend_high": hi}
    return {"Trend": est, "Trend_low": lo, "Trend_high": hi, "TrendSource": "data",
            "DataTrend": est, "DataTrend_low": lo, "DataTrend_high": hi}


def prepare_race(session_key: int, s_per_lap: float | None = None) -> dict:
    """Load, clean and fuel-correct one race. Keeps the raw laps for pit loss.

    s_per_lap=None (default) estimates the fuel + track trend from the data.
    """
    raw = load_race_laps(session_key)
    clean, log = clean_laps(raw)
    trend = estimate_race_trend(clean) if s_per_lap is None else {
        "Trend": s_per_lap, "Trend_low": s_per_lap, "Trend_high": s_per_lap,
        "TrendSource": "fixed"}
    return {"key": session_key, "name": RACES.get(session_key, raw["GrandPrix"].iloc[0]),
            "raw": raw, "clean": fuel_correct(clean, trend["Trend"]), "log": log,
            "trend": trend, "total_laps": raw.attrs["total_laps"]}


# ── 5. Degradation model: wear rate per compound ─────────────────────────────
#
# Model, for every clean lap i in stint s on compound c:
#
#     fuel-corrected lap time  =  stint level(s)  +  wear rate(c) × tire age  +  noise
#
# "Stint level" soaks up everything that is constant within a stint: how fast
# the car and driver are, track evolution, the tire's fresh pace. So the wear
# rate is learned only from how lap time changes *within* each stint, which
# means a fast car is never compared with a slow car.
#
# The standard trick for fitting this (ordinary least squares with one
# intercept per stint, a.k.a. "fixed effects") is to subtract each stint's
# average from both lap time and tire age, then fit a line through the origin.

def _within_stint(df: pd.DataFrame, col: str) -> pd.Series:
    """Value minus its stint average."""
    return df[col] - df.groupby(["Driver", "Stint"])[col].transform("mean")


def _stint_sums(df: pd.DataFrame) -> pd.DataFrame:
    """Per-stint building blocks of the slope: Σx·y and Σx² (x = age, y = time)."""
    x = _within_stint(df, "TyreLife")
    y = _within_stint(df, "LapTime_fc")
    return pd.DataFrame({"sxy": x * y, "sxx": x * x,
                         "Driver": df["Driver"], "Stint": df["Stint"]}
                        ).groupby(["Driver", "Stint"])[["sxy", "sxx"]].sum()


def fit_wear_rates(clean: pd.DataFrame, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Wear rate (s/lap) per compound with a 95% bootstrap range.

    Bootstrap: draw the stints again at random, with replacement, 1,000
    times and refit. Whole stints are resampled (not single laps) because
    laps on the same set of tires are not independent of each other.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for comp in SLICKS:
        d = clean[clean["Compound"] == comp]
        if d.empty:
            continue
        s = _stint_sums(d)
        sxy, sxx = s["sxy"].to_numpy(), s["sxx"].to_numpy()
        idx = rng.integers(0, len(s), size=(n_boot, len(s)))
        boots = sxy[idx].sum(axis=1) / sxx[idx].sum(axis=1)
        rows.append({"Compound": comp,
                     "WearRate": sxy.sum() / sxx.sum(),
                     "CI_low": np.percentile(boots, 2.5),
                     "CI_high": np.percentile(boots, 97.5),
                     "Stints": len(s), "Laps": len(d),
                     "MaxAge": int(d["TyreLife"].max())})
    return pd.DataFrame(rows)


def fresh_tire_offsets(clean: pd.DataFrame, rates: pd.DataFrame) -> pd.Series:
    """How much faster/slower each compound is when new, relative to MEDIUM.

    Each stint's pace extrapolated back to tire age 0 is explained as
    (driver's pace) + (compound offset). Drivers who used two or more
    compounds are what lets the two be separated.
    """
    rate = rates.set_index("Compound")["WearRate"]
    st = clean.groupby(["Driver", "Stint", "Compound"]).agg(
        t=("LapTime_fc", "mean"), age=("TyreLife", "mean")).reset_index()
    st["level0"] = st["t"] - st["Compound"].map(rate) * st["age"]
    X = pd.get_dummies(st["Driver"], dtype=float)
    for comp in [c for c in SLICKS if c != "MEDIUM" and c in st["Compound"].values]:
        X[comp] = (st["Compound"] == comp).astype(float)
    coef, *_ = np.linalg.lstsq(X.to_numpy(), st["level0"].to_numpy(), rcond=None)
    coef = pd.Series(coef, index=X.columns)
    return pd.Series({c: (0.0 if c == "MEDIUM" else coef.get(c, np.nan))
                      for c in SLICKS if c in st["Compound"].values})


# ── 6. Does it beat the baseline? (held-out drivers) ─────────────────────────
def holdout_test(clean: pd.DataFrame) -> pd.Series:
    """Leave one driver out at a time; predict that driver's laps.

    Every model is given each held-out stint's average pace, so the test is
    purely about the *shape* of lap time over the stint:
      - no_wear  : flat line (tires don't wear)
      - linear   : wear rate learned from the *other* drivers
      - quadratic: adds a curve ("tire cliff"), also learned from others
    Score = mean absolute error in seconds per lap (lower is better).
    """
    d = clean.copy()
    d["x"] = _within_stint(d, "TyreLife")
    d["x2"] = _within_stint(d.assign(a2=d["TyreLife"] ** 2), "a2")
    d["y"] = _within_stint(d, "LapTime_fc")
    err = {"no_wear": [], "linear": [], "quadratic": []}
    for drv in d["Driver"].unique():
        for comp, test in d[d["Driver"] == drv].groupby("Compound"):
            train = d[(d["Driver"] != drv) & (d["Compound"] == comp)]
            if train["Stint"].count() == 0:
                continue
            b1 = (train["x"] * train["y"]).sum() / (train["x"] ** 2).sum()
            b2, *_ = np.linalg.lstsq(train[["x", "x2"]].to_numpy(),
                                     train["y"].to_numpy(), rcond=None)
            err["no_wear"] += list(test["y"].abs())
            err["linear"] += list((test["y"] - b1 * test["x"]).abs())
            err["quadratic"] += list((test["y"] - test[["x", "x2"]].to_numpy() @ b2).abs())
    return pd.Series({k: float(np.mean(v)) for k, v in err.items()})


# ── 7. Pit loss: what a pit stop costs ───────────────────────────────────────
def pit_loss(race: dict) -> dict:
    """Time lost to a pit stop, measured from lap times.

    For each green-flag stop: (in-lap + out-lap) − 2 × the driver's typical
    clean lap around that point in the race. Stops touching a safety car or
    VSC are skipped (they are much cheaper and would bias the number).
    """
    raw, clean = race["raw"], race["clean"]
    losses = []
    for _, lap in raw[raw["PitIn"]].iterrows():
        drv, n = lap["Driver"], lap["LapNumber"]
        out = raw[(raw["Driver"] == drv) & (raw["LapNumber"] == n + 1)]
        if out.empty or lap["Neutralised"] or out["Neutralised"].iloc[0]:
            continue
        near = clean[(clean["Driver"] == drv) & (clean["LapNumber"].between(n - 5, n + 6))]
        if len(near) < 3:
            continue
        losses.append(lap["LapTime_s"] + out["LapTime_s"].iloc[0]
                      - 2 * near["LapTime_s"].median())
    lane = fetch("pit", session_key=race["key"])["lane_duration"].dropna()
    return {"PitLoss": float(np.median(losses)), "Stops": len(losses),
            "PitLaneMedian": float(lane.median())}


# ── 8. Race simulator and pit-window search ──────────────────────────────────
def stint_time(comp: str, n: int, rate: pd.Series, offset: pd.Series) -> float:
    """Total tire-related time for one stint of n laps on fresh tires.

    Lap k of the stint costs offset(compound) + wear_rate(compound) × k.
    Base pace and fuel burn are the same for every strategy, so they cancel
    out when strategies are compared and are left out here.
    """
    return n * offset[comp] + rate[comp] * n * (n + 1) / 2


def search_strategies(total_laps: int, rate: pd.Series, offset: pd.Series,
                      loss: float, max_age: pd.Series) -> pd.DataFrame:
    """Try every 1-stop and 2-stop plan; return them sorted by race time.

    Rules applied: at least two different dry compounds (F1 regulation),
    and no stint longer than the oldest tire seen in this race's clean data
    on that compound (we don't trust the straight line beyond the data).
    Lap 1 is treated as a normal lap; that is the same for every plan.
    """
    comps = list(rate.index)
    rows = []
    for c1 in comps:
        for c2 in comps:
            for L in range(1, total_laps):
                n1, n2 = L, total_laps - L
                if c1 == c2 or n1 > max_age[c1] or n2 > max_age[c2]:
                    continue
                t = stint_time(c1, n1, rate, offset) + stint_time(c2, n2, rate, offset) + loss
                rows.append({"Stops": 1, "Plan": f"{c1[0]}-{c2[0]}", "Pit1": L, "Pit2": np.nan, "Time": t})
            for c3 in comps:
                if len({c1, c2, c3}) < 2:
                    continue
                for L1 in range(1, total_laps - 1):
                    for L2 in range(L1 + 1, total_laps):
                        n = (L1, L2 - L1, total_laps - L2)
                        if any(k > max_age[c] for k, c in zip(n, (c1, c2, c3))):
                            continue
                        t = sum(stint_time(c, k, rate, offset) for k, c in zip(n, (c1, c2, c3))) + 2 * loss
                        rows.append({"Stops": 2, "Plan": f"{c1[0]}-{c2[0]}-{c3[0]}",
                                     "Pit1": L1, "Pit2": L2, "Time": t})
    out = pd.DataFrame(rows).sort_values("Time").reset_index(drop=True)
    out["Delta"] = out["Time"] - out["Time"].iloc[0]
    return out


def pit_window(strategies: pd.DataFrame, within_s: float = 1.0) -> dict:
    """Best plan, and the range of first-stop laps within `within_s` of it."""
    best = strategies.iloc[0]
    # Window = every first-stop lap, for the best plan's compound sequence,
    # that finishes within `within_s` of the best race time.
    same = strategies[(strategies["Plan"] == best["Plan"]) & (strategies["Delta"] <= within_s)]
    one = strategies[strategies["Stops"] == 1]
    return {"BestPlan": best["Plan"], "BestStops": int(best["Stops"]),
            "BestPit1": int(best["Pit1"]),
            "BestPit2": None if pd.isna(best["Pit2"]) else int(best["Pit2"]),
            "Window1From": int(same["Pit1"].min()), "Window1To": int(same["Pit1"].max()),
            "Window2From": None if best["Stops"] == 1 else int(same["Pit2"].min()),
            "Window2To": None if best["Stops"] == 1 else int(same["Pit2"].max()),
            "Best1StopPlan": one["Plan"].iloc[0] if len(one) else None,
            "Best1StopLap": int(one["Pit1"].iloc[0]) if len(one) else None,
            "OneStopPenalty_s": float(one["Delta"].iloc[0]) if len(one) else None}


def actual_strategies(race: dict, top: int = 10) -> pd.DataFrame:
    """What the top finishers actually did: compounds and pit laps."""
    res = fetch("session_result", session_key=race["key"])
    res = res.dropna(subset=["position"]).sort_values("position").head(top)
    st = fetch("stints", session_key=race["key"])
    names = race["raw"].drop_duplicates("DriverNumber").set_index("DriverNumber")["Driver"]
    rows = []
    for _, r in res.iterrows():
        s = st[st["driver_number"] == r["driver_number"]].sort_values("stint_number")
        rows.append({"Pos": int(r["position"]), "Driver": names.get(r["driver_number"], r["driver_number"]),
                     "Plan": "-".join(str(c)[0] for c in s["compound"]),
                     "PitLaps": list(s["lap_end"].iloc[:-1].astype(int))})
    return pd.DataFrame(rows)


# ── 9. Run everything ────────────────────────────────────────────────────────
def _window_at(race: dict, k: float, loss: float) -> dict:
    """Re-run the strategy search with a different fuel + track trend."""
    c = fuel_correct(race["clean"], k)
    r = fit_wear_rates(c, n_boot=10)
    r["FreshOffset"] = r["Compound"].map(fresh_tire_offsets(c, r))
    r = r.set_index("Compound")
    return pit_window(search_strategies(race["total_laps"], r["WearRate"],
                                        r["FreshOffset"], loss, r["MaxAge"]))


def _fmt(w: dict) -> str:
    s = f"{w['BestPlan']} stop1 {w['Window1From']}-{w['Window1To']}"
    return s + ("" if w["Window2From"] is None else f" stop2 {w['Window2From']}-{w['Window2To']}")


def run_model(races: dict = RACES, s_per_lap: float | None = None,
              verbose: bool = True) -> dict:
    rates_all, windows, tests, prepared = [], [], [], []
    for key in races:
        race = prepare_race(key, s_per_lap)
        clean = race["clean"]
        rates = fit_wear_rates(clean)
        offsets = fresh_tire_offsets(clean, rates)
        rates["FreshOffset"] = rates["Compound"].map(offsets)
        rates.insert(0, "Race", race["name"])
        rates["TrackTempC"] = round(clean["TrackTemp"].mean(), 1)
        rates_all.append(rates)

        test = holdout_test(clean)
        tests.append({"Race": race["name"], **test.round(4).to_dict()})

        pl = pit_loss(race)
        r = rates.set_index("Compound")
        strat = search_strategies(race["total_laps"], r["WearRate"], r["FreshOffset"],
                                  pl["PitLoss"], r["MaxAge"])
        win = pit_window(strat)
        tr = race["trend"]
        sens = {"AtTrendLow": _fmt(_window_at(race, tr["Trend_low"], pl["PitLoss"])),
                "AtTrendHigh": _fmt(_window_at(race, tr["Trend_high"], pl["PitLoss"]))}
        windows.append({"Race": race["name"], "Laps": race["total_laps"], **tr, **pl, **win, **sens})
        race.update(rates=rates, strategies=strat, window=win, pit=pl,
                    actual=actual_strategies(race))
        if verbose:
            print(f"\n=== {race['name']} ({race['total_laps']} laps) ===")
            print(race["log"].to_string(index=False))
            print(rates.round(3).to_string(index=False))
            print("Held-out MAE (s/lap):", test.round(3).to_dict())
            print("Pit loss:", {k: round(v, 2) if isinstance(v, float) else v for k, v in pl.items()})
            print("Fuel + track trend:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in tr.items()})
            print("Window:", _fmt(win), "| at trend low:", sens["AtTrendLow"], "| at trend high:", sens["AtTrendHigh"])
            print(race["actual"].to_string(index=False))
        prepared.append(race)
    return {"rates": pd.concat(rates_all, ignore_index=True),
            "windows": pd.DataFrame(windows),
            "tests": pd.DataFrame(tests),
            "races": prepared}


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
    elif cmd == "model":
        res = run_model()
        res["rates"].to_csv(DATA_DIR / "degradation_results.csv", index=False)
        res["windows"].to_csv(DATA_DIR / "pit_window_results.csv", index=False)
        res["tests"].to_csv(DATA_DIR / "holdout_test_results.csv", index=False)
        print("\nSaved → data/degradation_results.csv, pit_window_results.csv, holdout_test_results.csv")
