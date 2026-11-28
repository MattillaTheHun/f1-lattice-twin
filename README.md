# 🏎️ F1 Lattice Twin

**A data-driven digital twin of a Formula 1 car that measures tire degradation and predicts the optimal pit window from real race data.**

Every lap, an F1 team has to answer one costly question: *how fast are the tires wearing out, and when should we pit?* Pit too early and you waste time on a tire that still had life; pit too late and you lose more and more time every lap. This project rebuilds that decision from the raw data. It measures how much pace each tire loses per lap from official timing, then uses that to find the pit lap that loses the least total race time.

---

## The result

![Tire wear per compound and the optimal pit window, 2026 United States GP](notebooks/figures/tire_degradation_pit_window.png)

- **Tires lose 0.04–0.18 seconds per lap of age**, depending on the track and compound (12 compound-track combinations across 4 races of the 2026 season). At Austin, every compound cost 0.06–0.08 s/lap.
- **Modeling that wear predicts lap times 27–42% more accurately** than assuming tires don't wear, tested on drivers the model never saw.
- **At Austin, the model's pit window was laps 24–31. The race winner and three other top-10 cars that stopped once pitted on laps 24–25.** It also showed the call was close: the best two-stop plan was only 3.5 s slower over 56 laps, and the real top 10 split 7 one-stop vs. 3 two-stop.
- **At Budapest, the model favored two stops** across its whole range of uncertainty, and 9 of the top 10 stopped two or more times.

## Results across all four races

| Race (2026) | Wear, s per lap of tire age (soft / medium / hard) | Model's best plan | What the top 10 actually did |
|---|---|---|---|
| **Austin** | 0.065 / 0.082* / 0.067 | 1 stop, laps 24–31 | 7 one-stopped; 4 of them (incl. the winner) pitted on laps 24–25 ✅ |
| **Budapest** | 0.055 / 0.056 / 0.089 | 2 stops, laps 20–29 and 41–50 | 9 of 10 stopped two or more times ✅ |
| **Barcelona** | 0.076* / 0.181 / 0.132 | 2 stops, laps 22–29 and 48–53 | All stopped two or more times ✅, but made their first stop earlier (laps 11–22) ❌ |
| **Melbourne** | 0.095* / 0.040* / 0.069 | 2 stops | 7 one-stopped; 8 of 10 made their first stop under a safety car or VSC, which is cheaper and can't be predicted ❌ |

<sub>*Fewer than 10 stints, so the uncertainty range is wide (see [the full table](docs/tire_model_explained.md)). Every number here is produced by `src/tire_model.py`.</sub>

**What held up:**
- Pit-stop cost measured from lap times (17–24 s) matched the separately timed pit-lane durations to within about 3 s.
- A curved "tire cliff" model was no better than a straight line, so the simpler model stayed.

**What didn't:**
- Soft vs. hard tires didn't separate cleanly at most tracks. Drivers *manage* their tires, so the data measures wear as raced, not the tire's limit.
- Fresh-tire pace was the least reliable number. The model trusts *when* to pit more than *which compound* to start on.
- Undercuts (pitting early to jump a rival) are a strategy choice about track position, not tire wear, and are out of scope.

**The biggest lever was a hidden assumption.** Cars get faster as they burn fuel and as the track gains rubber, and that masks tire wear one-for-one. Instead of using a rule of thumb, the model estimates the effect from the race itself: a pit stop resets tire age to zero but not the lap count. For three of the four races, that narrowed the uncertainty at least threefold, to estimates of 0.05–0.07 s/lap (Melbourne had too many safety cars and keeps a rule of thumb).

## The live twin: learning during the race

The model above analyses a race after it's over. A real strategist has to decide *during* the race, with only the laps run so far. So the twin also runs live. It starts each stint with a pre-race belief about the tire's wear, taken from the *other* races, and a Kalman filter updates that belief after every lap, weighting the pre-race belief and the new evidence by how reliable each is.

![Live replay of the Austin winner's first stint](notebooks/figures/live_twin.png)

- **Forecasting 10 laps ahead,** which is what a pit call needs, the live twin is off by **0.75 s** on average. That compares with 1.11 s for "the next lap will be like the last one" and 1.40 s for learning from this car's laps alone with no pre-race belief. **Combining prior knowledge with live data beats either one alone.**
- **Its uncertainty is honest:** 94% of lap times landed inside its 95% band.
- **Replaying the Austin winner's first stint:** from lap 13 onward, the live pit call stayed between laps 24 and 30. He pitted on lap 24, inside the twin's uncertainty band the whole way.
- **The limit:** even after 20 clean laps, the wear estimate is only known to ±0.03 s/lap, because lap times are noisy. That's the case for fusing more sensors, such as tire temperatures, which teams have and public data doesn't.

## Why tires wear: the chemical engineering view

A racing tire grips mostly through *hysteresis*. The tread rubber deforms over tiny bumps in the asphalt and turns that energy into heat, and this effect is strongest in a temperature band set by the rubber's **glass transition temperature (Tg)**. Softer compounds are blended to work in a lower temperature window, so they grip harder but wear faster. Harder compounds need more heat to work but last longer. Track temperature moves each tire around its working window. In this data, the two hot races (about 50 °C track) averaged 0.10 s/lap of wear vs. 0.07 for the two cooler ones (about 36 °C). With only 4 tracks, and Barcelona's abrasive surface driving most of the gap, that's a hint, not a finding. This paragraph is the physical explanation; the model doesn't measure Tg (the public data has no tire temperatures).

## Beyond F1: the same math as predictive maintenance

Choosing a pit lap is the textbook **age-replacement problem** from reliability engineering. A part wears at a measurable rate, replacing it costs fixed downtime, and running it longer costs more every cycle. The best replacement point balances the two. Swap "tire" for a drill bit, a pump seal or a filter, "lap time" for throughput or energy use, and "pit loss" for maintenance downtime, and the model carries over. So does the lesson from this project: find the assumption that drives the decision, and replace it with data.

## Recommended next steps

**1. Next up: fuse a physics-based tire-energy signal into the live twin.** The live twin's main limitation is speed of learning. Lap times are noisy, so it takes about 20 laps to pin the wear rate down to ±0.03 s/lap, which is late for a decision that matters around lap 15. Lap time is a *lagging* signal: it shows wear after it has happened. The car's own telemetry (braking, cornering, throttle, already fused in stages 1–3) shows how hard each tire is being worked as it happens, which makes it a *leading* signal. The plan is a simple heat-balance estimate of the energy put into the tires each lap, grounded in rubber's temperature-dependent grip (the Tg physics above), fed into the Kalman filter as a second sensor. **Why this first:** it attacks the biggest measured weakness, it reuses the pipeline already built, and it's the step where chemical engineering adds something a pure data model can't. **Success test:** a wear estimate that converges in fewer laps, with the same honest calibration.

**2. Then: make the pit call risk-aware.** The model currently optimises for a clean race. Melbourne showed that safety cars rewrite strategy: 8 of the top 10 made their first stop under one. Weighting each plan by the historical chance of a safety car would turn "the fastest plan" into "the best plan on average". That's the decision real strategists actually make.

---

## What's built

| Stage | Status | What it does |
|---|---|---|
| **1. Sensor-fusion pipeline** | ✅ Done | Pulls official timing and telemetry through [FastF1](https://docs.fastf1.dev/) and merges car sensors (speed, RPM, throttle, brake, X/Y position) with asynchronous track and air temperature by nearest timestamp |
| **2. Multi-race dataset** | ✅ Done | 2,500+ fused telemetry points across 3 very different 2025 circuits: Monza (high speed), Monaco (slow, technical) and Spa (mixed), plus a Norris vs. Piastri teammate comparison in the same car |
| **3. Exploratory analysis** | ✅ Done | Track maps and channel-by-channel lap traces (below) |
| **4. Model design** | ✅ Done | Architecture and validation plan: [docs/model_architecture.md](docs/model_architecture.md) |
| **5. Tire-degradation and pit-window predictor** | ✅ Done | Wear rate per compound from 2026 race data, tested on held-out drivers, plus a race simulator that finds the optimal pit window ([results above](#the-result), [how it works](docs/tire_model_explained.md)) |
| **6. Live-updating twin** | ✅ Done | A Kalman filter that starts from what other races taught it, learns each tire's wear lap by lap, and updates the pit call as the race unfolds ([results](#the-live-twin-learning-during-the-race)) |
| **7. Tire-energy sensor for the live twin** | 💡 Next | Telemetry-based heat-balance signal so the twin learns wear in fewer laps ([why](#recommended-next-steps)) |

## How the tire model works

1. **Data:** lap-by-lap timing for every car in four 2026 races from [OpenF1](https://openf1.org), a free, open source of official F1 timing data. Each lap includes lap time, tire compound and age, safety-car messages, the gap to the car ahead and track temperature.
2. **Clean:** keep only normal racing laps. Pit laps, safety-car laps, deleted laps and laps run in another car's dirty air are dropped, and every rule logs how many laps it removed.
3. **Correct:** add back the time cars gain as fuel burns and the track rubbers in, estimated from each race.
4. **Measure wear:** for each compound, fit how lap time rises with tire age *within* each stint, so a fast car is never compared with a slow one. Uncertainty ranges come from resampling whole stints 1,000 times.
5. **Validate:** predict the lap times of each driver using only the other drivers' data, and check that this beats a "tires don't wear" baseline.
6. **Optimize:** simulate every legal one- and two-stop plan, add the measured pit-stop cost, and report the pit laps that finish within 1 second of the best.

Design choices are deliberately simple-first: a model only earns its place by beating a simpler baseline. A full walkthrough, including every stress test and why each of the four races was chosen, is in [docs/tire_model_explained.md](docs/tire_model_explained.md).

## Reading a lap like an engineer

<p align="center">
  <img src="notebooks/figures/track_map_speed.png" alt="Lando Norris's fastest lap at Monza, colored by speed" width="340">
</p>

<p align="center"><em>Lando Norris's fastest lap of the 2025 Italian Grand Prix (1:20.901), rebuilt from raw position and speed telemetry.<br>Yellow is above 300 km/h; purple marks the heavy braking zones into the chicanes.</em></p>

![Speed, throttle, brake and RPM traces for one Monza lap](notebooks/figures/telemetry_channels.png)

Each corner shows up as the same signature: throttle drops to zero, the brake goes on, speed falls (by more than 250 km/h into Monza's first chicane), and then the driver gets back to full throttle as fast as the tires allow. As the tires wear, these braking and traction phases stretch out, and that's what shows up as lap-time loss in the model above.

## Project structure

```
src/         Telemetry pipeline, tire model (tire_model.py), live Kalman twin (live_twin.py) and charts
notebooks/   Exploratory analysis, tire-model walkthrough and figures
docs/        Model architecture, tire-model explainer and learning notes
data/        Generated locally (not committed)
```

## Run it yourself

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/tire_model.py model   # downloads 4 races from OpenF1 (free, no login) and fits the model
python src/plot_results.py       # redraws the results chart
python src/live_twin.py          # replays every stint live with the Kalman filter
```

The telemetry pipeline (`src/build_dataset.py`) uses FastF1, which has required an [F1TV Access subscription](https://docs.fastf1.dev/) since October 2026. The tire model uses OpenF1 so that anyone can reproduce it for free.

---

*Built for fun by [Matt Janas](https://www.linkedin.com/in/mattjanas), a chemical engineer and Michigan Ross MBA candidate, applying the same data-driven modeling I've used to find and fix bottlenecks in manufacturing to my favorite sport.*

**More projects:** [github.com/MattillaTheHun](https://github.com/MattillaTheHun), including [swarm-mining-twin](https://github.com/MattillaTheHun/swarm-mining-twin), a robot swarm that maps and mines a hidden rare-earth vein.
