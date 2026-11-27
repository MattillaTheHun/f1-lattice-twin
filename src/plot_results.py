"""
Headline chart for the tire model: notebooks/figures/tire_degradation_pit_window.png

Left : how much pace each compound loses per lap of tire age (Austin 2026)
Right: total race time vs. the lap you make your one pit stop, with the
       model's pit window and the laps the real top-10 one-stoppers pitted.

Run:  venv/bin/python src/plot_results.py
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tire_model as tm  # noqa: E402

FIG = ROOT / "notebooks" / "figures" / "tire_degradation_pit_window.png"
HEADLINE = 11396  # Austin

# Pirelli's convention is red / yellow / white. White is invisible on a white
# page, so hard is a slate gray; each compound also gets its own marker and a
# direct label, so colour is never the only cue.
STYLE = {"SOFT": ("#D7261E", "o"), "MEDIUM": ("#C98F00", "s"), "HARD": ("#5F6B7A", "^")}
LABEL_POS = {22: (-9, -12, "right"), 24: (-9, -15, "right"), 25: (9, -15, "left")}
INK, MUTED, GRID ="#1F2328", "#656D76", "#E6E8EB"


def time_lost_vs_new(clean: pd.DataFrame, rates: pd.Series) -> pd.DataFrame:
    """Each lap's fuel-corrected time minus its stint's pace on a brand-new tire."""
    g = clean.groupby(["Driver", "Stint"])
    level0 = g["LapTime_fc"].transform("mean") - clean["Compound"].map(rates) * g["TyreLife"].transform("mean")
    return clean.assign(Lost=clean["LapTime_fc"] - level0)


def one_stop_curve(strategies: pd.DataFrame) -> pd.Series:
    """Fastest one-stop race time for each pit lap (any legal compound pair)."""
    one = strategies[strategies["Stops"] == 1]
    return one.groupby("Pit1")["Time"].min()


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    res = tm.run_model(races={HEADLINE: tm.RACES[HEADLINE]}, verbose=False)
    race = res["races"][0]
    rates = race["rates"].set_index("Compound")
    win = race["window"]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"wspace": 0.28})
    fig.patch.set_facecolor("white")

    # ── Left: wear per compound ──────────────────────────────────────────────
    lost = time_lost_vs_new(race["clean"], rates["WearRate"])
    for comp in tm.SLICKS:
        color, marker = STYLE[comp]
        d = lost[lost["Compound"] == comp]
        binned = d.groupby("TyreLife")["Lost"].agg(["mean", "size"])
        binned = binned[binned["size"] >= 5]
        a1.scatter(binned.index, binned["mean"], s=22, color=color, marker=marker,
                   alpha=0.45, linewidths=0, zorder=2)
        w, top = rates.loc[comp, "WearRate"], rates.loc[comp, "MaxAge"]
        ages = np.array([0, top])
        a1.plot(ages, w * ages, color=color, linewidth=2, zorder=3)
        a1.annotate(f"{comp.title()}  +{w:.3f} s/lap", (top, w * top), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9.5, color=INK)
    a1.axhline(0, color=MUTED, linewidth=0.8)
    a1.set_xlim(0, rates["MaxAge"].max() + 13)
    a1.set_xlabel("Tire age (laps)", color=MUTED, fontsize=10)
    a1.set_ylabel("Seconds slower than on a new tire", color=MUTED, fontsize=10)
    a1.set_title("Every lap of tire age costs 0.06–0.08 s", loc="left",
                 fontsize=13, color=INK, fontweight="bold", pad=24)
    a1.text(0, 1.01, "Dots: average clean-air lap at each tire age. Lines: fitted wear rate.",
            transform=a1.transAxes, fontsize=9, color=MUTED, va="bottom")
    style_axes(a1)

    # ── Right: race time vs pit lap ──────────────────────────────────────────
    strat = race["strategies"]
    best = strat["Time"].min()
    curve = one_stop_curve(strat) - best
    two_stop = strat[strat["Stops"] == 2]["Time"].min() - best
    a2.axvspan(win["Window1From"] - 0.5, win["Window1To"] + 0.5, color="#2F81F7", alpha=0.10, zorder=0)
    a2.plot(curve.index, curve.values, color=INK, linewidth=2, zorder=3)
    a2.axhline(two_stop, color=MUTED, linewidth=1.2, linestyle=(0, (4, 3)))
    a2.annotate(f"Best two-stop: +{two_stop:.1f} s", (curve.index.min() + 1, two_stop),
                xytext=(0, 4), textcoords="offset points", fontsize=9, color=MUTED)
    a2.text((win["Window1From"] + win["Window1To"]) / 2, 27.5,
            f"Model's pit window\nlaps {win['Window1From']}–{win['Window1To']}",
            ha="center", va="top", fontsize=9.5, color="#1F5FBF")

    # Where the real top-10 one-stoppers pitted
    act = race["actual"]
    one = act[act["PitLaps"].apply(len) == 1].copy()
    one["Lap"] = one["PitLaps"].str[0]
    for i, (lap, grp) in enumerate(one.groupby("Lap")):
        y = curve.get(lap, np.nan)
        a2.scatter([lap], [y], s=70, color="white", edgecolor=INK, linewidth=1.6, zorder=4)
        # Label placement (points offset, alignment), hand-tuned to avoid the
        # curve and each other; default = to the right of the circle.
        dx, dy, ha = LABEL_POS.get(lap, (9, -3, "left"))
        a2.annotate(f"{', '.join(grp['Driver'])} (lap {lap})", (lap, y),
                    xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=8.5, color=INK)
    a2.set_ylim(-2, 28)
    a2.set_xlim(curve.index.min() - 0.5, curve.index.max())
    a2.set_xlabel("Lap of the one pit stop", color=MUTED, fontsize=10)
    a2.set_ylabel("Race time vs. the best plan (s)", color=MUTED, fontsize=10)
    a2.set_title("Pit on laps 24–31 to lose the least time", loc="left",
                 fontsize=13, color=INK, fontweight="bold", pad=24)
    a2.text(0, 1.01, "Line: fastest one-stop for each pit lap. Circles: where the real top-10 one-stoppers pitted.",
            transform=a2.transAxes, fontsize=9, color=MUTED, va="bottom")
    style_axes(a2)

    fig.suptitle("2026 United States GP (Austin): tire wear and the optimal pit window",
                 x=0.07, y=1.02, ha="left", fontsize=11, color=MUTED)
    fig.text(0.07, -0.04, "Data: OpenF1 (official F1 timing). Clean green-flag, clean-air laps only; "
             "lap times corrected for fuel burn and track evolution, estimated from the race itself.",
             fontsize=8, color=MUTED)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=200, bbox_inches="tight")
    print(f"Saved → {FIG}")
    print("Window:", win, "| two-stop delta:", round(two_stop, 2))
    print(one[["Pos", "Driver", "Plan", "Lap"]].to_string(index=False))


if __name__ == "__main__":
    main()
