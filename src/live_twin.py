"""
Live-updating tire twin (stage 6): a Kalman filter that learns a tire's wear
rate lap by lap during a stint, and re-computes the pit call as it goes.

The idea in one paragraph
-------------------------
Before the race we already have a belief about how fast a compound wears,
taken from *other* races: a best guess plus an uncertainty. Each new lap time
is evidence. The Kalman filter combines the two by weighting each by how
much it can be trusted (precision = 1 / variance), exactly the
"precision-weighted average" of two sensors, repeated every lap. Early in a
stint the pre-race belief dominates; as laps accumulate, this car's own data
takes over and the uncertainty band shrinks.

State (what the filter tracks for one stint):
    pace0 : this car's lap time on a brand-new tire (fuel-corrected)
    wear  : seconds lost per lap of tire age
Measurement model:
    lap time = pace0 + wear × tire age + noise

To stay honest about "live", nothing from the race being replayed is used
before it happens: the wear prior and lap-time noise come from the other
three races, and fuel uses the fixed rule of thumb (not the trend estimated
from the full race).

Run:
    venv/bin/python src/live_twin.py          # metrics for all stints + chart
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tire_model as tm  # noqa: E402

FUEL = tm.FUEL_EFFECT_S_PER_LAP     # live: a team only knows the rule of thumb
WEAR_DRIFT_SD = 0.003               # how much the true wear rate may drift per lap (s/lap)
PACE0_PRIOR_SD = 2.0                # we know little about a car's pace before its first lap
FIG = ROOT / "notebooks" / "figures" / "live_twin.png"


# ── Pre-race knowledge from the other races ──────────────────────────────────
def build_priors(clean_by_race: dict) -> dict:
    """For each race: wear prior per compound and lap-time noise, from the OTHER races."""
    fits = {k: tm.fit_wear_rates(c, n_boot=10).set_index("Compound") for k, c in clean_by_race.items()}
    resid = {}
    for k, c in clean_by_race.items():
        w = c["Compound"].map(fits[k]["WearRate"])
        r = tm._within_stint(c, "LapTime_fc") - w * tm._within_stint(c, "TyreLife")
        resid[k] = r
    priors = {}
    for k in clean_by_race:
        others = [o for o in clean_by_race if o != k]
        comp = {}
        for c in tm.SLICKS:
            vals = [fits[o].loc[c, "WearRate"] for o in others if c in fits[o].index]
            # Spread across tracks is the honest uncertainty of "a new track";
            # floor it so the prior is never overconfident.
            comp[c] = (float(np.mean(vals)), float(max(np.std(vals), 0.03)))
        noise_sd = float(pd.concat([resid[o] for o in others]).std())
        priors[k] = {"wear": comp, "noise_sd": noise_sd}
    return priors


# ── The Kalman filter for one stint ──────────────────────────────────────────
def run_stint(laps: pd.DataFrame, wear_mean: float, wear_sd: float, noise_sd: float,
              learn_wear: bool = True) -> pd.DataFrame:
    """Replay one stint lap by lap. Before each lap: forecast it. After: update.

    learn_wear=False freezes the wear rate at the prior (the "no live
    learning" comparison); pace0 is still learned.
    """
    laps = laps.sort_values("LapNumber")
    first = laps.iloc[0]
    s = np.array([first["LapTime_fc"] - wear_mean * first["TyreLife"], wear_mean])
    P = np.diag([PACE0_PRIOR_SD ** 2, wear_sd ** 2 if learn_wear else 0.0])
    Q = np.diag([0.0, WEAR_DRIFT_SD ** 2 if learn_wear else 0.0])
    R = noise_sd ** 2
    rows = []
    for i, (_, lap) in enumerate(laps.iterrows()):
        H = np.array([1.0, lap["TyreLife"]])
        P = P + Q                                    # predict: wear may have drifted
        y_hat = H @ s                                # forecast this lap
        S = H @ P @ H + R                            # forecast variance
        y = lap["LapTime_fc"]
        if i > 0:                                    # lap 1 seeded the state; don't score it
            rows.append({"LapNumber": lap["LapNumber"], "TyreLife": lap["TyreLife"], "k": i,
                         "y": y, "y_hat": y_hat, "y_sd": np.sqrt(S),
                         "wear_before": s[1], "wear_sd_before": np.sqrt(P[1, 1])})
        K = P @ H / S                                # Kalman gain: how much to trust this lap
        s = s + K * (y - y_hat)                      # update belief
        P = P - np.outer(K, H @ P)
        if rows:
            rows[-1].update(pace_after=s[0], wear_after=s[1], wear_sd_after=np.sqrt(P[1, 1]))
        else:
            seed = {"wear_after": s[1], "wear_sd_after": np.sqrt(P[1, 1])}
    out = pd.DataFrame(rows)
    out.attrs["seed"] = seed
    return out


# ── Live pit call ────────────────────────────────────────────────────────────
def best_pit_lap(now_lap: int, age_now: int, wear_now: float, next_wear: float,
                 total_laps: int, pit_loss: float) -> int:
    """With the current tire wearing at wear_now and the next compound at
    next_wear, which lap from now on minimises the rest of the race (one stop)?"""
    best, best_t = None, np.inf
    for L in range(now_lap, total_laps):
        stay = L - now_lap                                  # more laps on this tire
        ages = np.arange(age_now + 1, age_now + stay + 1)
        n2 = total_laps - L
        t = wear_now * ages.sum() + pit_loss + next_wear * n2 * (n2 + 1) / 2
        if t < best_t:
            best, best_t = L, t
    return best


# ── Evaluate on every stint of every race ────────────────────────────────────
def evaluate():
    clean = {}
    races = {}
    for key in tm.RACES:
        r = tm.prepare_race(key, s_per_lap=FUEL)
        clean[key], races[key] = r["clean"], r
    priors = build_priors(clean)
    rows = []
    for key, c in clean.items():
        p = priors[key]
        for (drv, st), laps in c.groupby(["Driver", "Stint"]):
            comp = laps["Compound"].iloc[0]
            m, sd = p["wear"][comp]
            live = run_stint(laps, m, sd, p["noise_sd"], learn_wear=True)
            frozen = run_stint(laps, m, sd, p["noise_sd"], learn_wear=False)
            flat = run_stint(laps, m, 1.0, p["noise_sd"], learn_wear=True)   # ~no prior
            naive = laps.sort_values("LapNumber")["LapTime_fc"].shift(1).iloc[1:].to_numpy()
            live["err_live"] = (live["y"] - live["y_hat"]).abs()
            live["err_frozen"] = (frozen["y"] - frozen["y_hat"]).abs().to_numpy()
            live["err_noprior"] = (flat["y"] - flat["y_hat"]).abs().to_numpy()
            live["err_lastlap"] = np.abs(live["y"].to_numpy() - naive)
            live["inside_95"] = (live["y"] - live["y_hat"]).abs() <= 1.96 * live["y_sd"]
            live = live.assign(Race=tm.RACES[key], Driver=drv, Stint=st, Compound=comp)
            rows.append(live)
    return pd.concat(rows, ignore_index=True), priors, races, clean


def horizon_errors(ev: pd.DataFrame, clean: dict, priors: dict, horizons=(5, 10)) -> pd.DataFrame:
    """Forecast h clean laps ahead (what a pit call needs), not just the next lap.

    From the belief after lap i, predict lap i+h: pace0 + wear × (tire age at i+h).
    Naive comparison: "it'll be the same as the lap just run" (ignores wear).
    Frozen: wear fixed at the pre-race belief.
    """
    out = []
    for key, c in clean.items():
        p = priors[key]
        for (drv, st), laps in c.groupby(["Driver", "Stint"]):
            laps = laps.sort_values("LapNumber")
            comp = laps["Compound"].iloc[0]
            m, sd = p["wear"][comp]
            fits = {"Kalman (prior + learning)": run_stint(laps, m, sd, p["noise_sd"]),
                    "prior only (no learning)": run_stint(laps, m, sd, p["noise_sd"], learn_wear=False),
                    "no prior": run_stint(laps, m, 1.0, p["noise_sd"])}
            y, age = laps["LapTime_fc"].to_numpy(), laps["TyreLife"].to_numpy()
            n = len(laps)
            for h in horizons:
                for i in range(1, n - h):             # state after clean lap i (row i-1 of fits)
                    row = {"Race": tm.RACES[key], "h": h, "k": i,
                           "last lap (naive)": abs(y[i + h] - y[i])}
                    for name, f in fits.items():
                        st_ = f.iloc[i - 1]
                        row[name] = abs(y[i + h] - (st_["pace_after"] + st_["wear_after"] * age[i + h]))
                    out.append(row)
    return pd.DataFrame(out)


def summarise(ev: pd.DataFrame) -> pd.DataFrame:
    def block(d):
        return pd.Series({
            "laps": len(d),
            "last lap (naive)": d["err_lastlap"].mean(),
            "no prior": d["err_noprior"].mean(),
            "prior only (no learning)": d["err_frozen"].mean(),
            "Kalman (prior + learning)": d["err_live"].mean(),
            "inside 95% band": d["inside_95"].mean(),
        })
    parts = {"all laps": ev, "first 5 laps of stint": ev[ev["k"] <= 5],
             "lap 15+ of stint": ev[ev["k"] >= 15]}
    return pd.DataFrame({k: block(v) for k, v in parts.items()}).T


# ── Chart: one stint replayed live ───────────────────────────────────────────
def chart(ev, priors, races, clean, key, driver, stint):
    race = races[key]
    laps = clean[key]
    laps = laps[(laps["Driver"] == driver) & (laps["Stint"] == stint)]
    comp = laps["Compound"].iloc[0]
    m, sd = priors[key]["wear"][comp]
    live = run_stint(laps, m, sd, priors[key]["noise_sd"])
    pl = tm.pit_loss(race)["PitLoss"]
    # The question is *when* to pit given the team's plan, so use the compound
    # the driver actually switched to next.
    raw = race["raw"]
    nxt = raw[(raw["Driver"] == driver) & (raw["Stint"] == stint + 1)]["Compound"]
    next_c = nxt.iloc[0] if len(nxt) else min([c for c in tm.SLICKS if c != comp],
                                              key=lambda c: priors[key]["wear"][c][0])
    next_w = priors[key]["wear"][next_c][0]
    calls = []
    for _, r in live.iterrows():
        lap, age = int(r["LapNumber"]), int(r["TyreLife"])
        w, wsd = r["wear_after"], r["wear_sd_after"]
        calls.append({"LapNumber": lap,
                      "call": best_pit_lap(lap, age, w, next_w, race["total_laps"], pl),
                      "lo": best_pit_lap(lap, age, w + 1.96 * wsd, next_w, race["total_laps"], pl),
                      "hi": best_pit_lap(lap, age, max(w - 1.96 * wsd, 1e-4), next_w, race["total_laps"], pl)})
    calls = pd.DataFrame(calls)
    actual = race["raw"][(race["raw"]["Driver"] == driver) & (race["raw"]["Stint"] == stint)]["LapNumber"].max()

    INK, MUTED, GRID, BLUE = "#1F2328", "#656D76", "#E6E8EB", "#2F81F7"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.0), gridspec_kw={"wspace": 0.28})
    x = live["LapNumber"]
    a1.fill_between(x, live["wear_after"] - 1.96 * live["wear_sd_after"],
                    live["wear_after"] + 1.96 * live["wear_sd_after"], color=BLUE, alpha=0.15, linewidth=0)
    a1.plot(x, live["wear_after"], color=BLUE, linewidth=2)
    a1.axhline(m, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    a1.annotate(f"Pre-race belief (other tracks): {m:.3f} s/lap", (x.iloc[0], m), xytext=(0, -14),
                textcoords="offset points", fontsize=9, color=MUTED)
    a1.annotate(f"After lap {int(x.iloc[-1])}: {live['wear_after'].iloc[-1]:.3f} "
                f"± {1.96 * live['wear_sd_after'].iloc[-1]:.3f} s/lap",
                (x.iloc[-1], live["wear_after"].iloc[-1] + 1.96 * live["wear_sd_after"].iloc[-1]),
                xytext=(0, 8), textcoords="offset points",
                ha="right", fontsize=9.5, color=INK)
    a1.set_xlabel("Race lap", color=MUTED, fontsize=10)
    a1.set_ylabel("Estimated wear rate (s per lap of tire age)", color=MUTED, fontsize=10)
    a1.set_title("The twin learns this tire's wear lap by lap", loc="left", fontsize=13,
                 color=INK, fontweight="bold", pad=24)
    a1.text(0, 1.01, "Line: live estimate. Band: 95% uncertainty, shrinking as evidence arrives.",
            transform=a1.transAxes, fontsize=9, color=MUTED, va="bottom")

    a2.fill_between(calls["LapNumber"], calls["lo"], calls["hi"], color=BLUE, alpha=0.15, linewidth=0, step="mid")
    a2.plot(calls["LapNumber"], calls["call"], color=BLUE, linewidth=2, drawstyle="steps-mid")
    a2.axhline(actual, color=INK, linewidth=1.2, linestyle=(0, (4, 3)))
    a2.annotate(f"{driver} actually pitted: lap {actual}", (calls["LapNumber"].iloc[0], actual),
                xytext=(0, 6), textcoords="offset points", fontsize=9.5, color=INK)
    a2.set_xlabel("Race lap (when the call is made)", color=MUTED, fontsize=10)
    a2.set_ylabel("Recommended pit lap", color=MUTED, fontsize=10)
    a2.set_title("…and updates its pit call as it goes", loc="left", fontsize=13,
                 color=INK, fontweight="bold", pad=24)
    a2.text(0, 1.01, f"One stop, then {next_c.lower()}s to the end. Band: pit call across the wear uncertainty.",
            transform=a2.transAxes, fontsize=9, color=MUTED, va="bottom")
    from matplotlib.ticker import MaxNLocator
    for ax in (a1, a2):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    fig.suptitle(f"Live replay: {driver}, {comp.lower()} tires, 2026 {tm.RACES[key]} "
                 f"(clean-air laps only; nothing from this race used before it happens)",
                 x=0.07, y=1.02, ha="left", fontsize=11, color=MUTED)
    fig.savefig(FIG, dpi=200, bbox_inches="tight")
    return live, calls, actual


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    ev, priors, races, clean = evaluate()
    print("Pre-race wear priors (mean, sd) per race, from the other races:")
    for k, p in priors.items():
        print(f"  {tm.RACES[k]:10s}", {c: tuple(round(v, 3) for v in mv) for c, mv in p["wear"].items()},
              "noise sd", round(p["noise_sd"], 3))
    s = summarise(ev)
    print("\nOne-lap-ahead forecast error (mean absolute, s) and calibration:")
    print(s.round(3).to_string())
    s.round(4).to_csv(tm.DATA_DIR / "live_twin_results.csv")
    hz = horizon_errors(ev, clean, priors)
    cols = ["last lap (naive)", "no prior", "prior only (no learning)", "Kalman (prior + learning)"]
    ht = hz.groupby("h")[cols].mean()
    ht.insert(0, "forecasts", hz.groupby("h").size())
    print("\nForecast error h clean laps ahead (mean absolute, s):")
    print(ht.round(3).to_string())
    print("\nSame, by race, 10 laps ahead:")
    print(hz[hz["h"] == 10].groupby("Race")[cols].mean().round(3).to_string())
    ht.round(4).to_csv(tm.DATA_DIR / "live_twin_horizon_results.csv")
    sd = ev.groupby("k")["wear_sd_after"].mean()
    live, calls, actual = chart(ev, priors, races, clean, 11396, "ANT", 1)   # Austin winner, stint 1
    print("\nLive pit call for ANT (Austin winner), by lap:", dict(zip(calls["LapNumber"], calls["call"])),
          "| actual pit lap:", actual, f"| saved → {FIG}")
    print("\nAverage 95% half-width of the wear estimate after k clean laps:",
          {k: round(1.96 * sd[k], 3) for k in (1, 3, 5, 10, 15, 20) if k in sd.index})
