# Tire-Degradation Model, Explained

A plain-English guide to how the stage 5 model works: where the data comes from, how it is cleaned, which methods are used and why. Sections are added as each part of the model is built.

---

## 1. Where the data comes from

**Source: [OpenF1](https://openf1.org).** OpenF1 is a free, open API that republishes Formula 1's official live-timing data. Race history from 2023 onward needs no account or key, so anyone can re-run this project.

**Why not FastF1, which the rest of the repo uses?** In October 2026, Formula 1 put its data feed behind a login, and FastF1 now needs a paid F1TV subscription. I moved the tire model to OpenF1 so the results stay reproducible for anyone. To make sure the switch didn't change the data, I loaded the same race (2025 Italian GP) from both sources. Compound and tire age matched on all 974 laps. Lap times matched on every lap except lap 1, which the model drops anyway.

**What we pull for each race** (6 requests, saved locally after the first download):

| Endpoint | What it gives us |
|---|---|
| `laps` | Every lap of every driver: lap time, start time, whether it's a pit-exit lap |
| `stints` | Each set of tires: compound (soft/medium/hard), first and last lap, tire age when fitted |
| `race_control` | Official race-control messages: safety car, VSC, red flag, deleted lap times |
| `weather` | Track and air temperature, rain, about once a minute |
| `drivers` | Driver codes and team names |
| `sessions` | Which races exist and their IDs |

## 2. How the data is cleaned

The goal is to keep only laps that reflect **normal racing on a dry tire**, so that the remaining change in lap time is mostly tire wear. Each rule logs how many laps it removed.

1. **Drop laps that aren't racing:** lap 1 (standing start), laps into and out of the pits, laps under safety car / VSC / red flag (worked out from the race-control message times), the lap right after a neutralisation (cold tires, bunched-up field), and laps deleted by the stewards.
2. **Dry tires only:** drop rain laps and intermediate/wet tires.
3. **Clean air only:** drop laps run less than 1.5 s behind another car. A car stuck in dirty air runs at the pace of the car ahead, so its lap time says little about its own tires. This removes about a quarter of laps (see section 4 for why it was added).
4. **Outliers:** drop laps more than 7% slower than the median of that driver's stint. These catch mistakes and battles.
5. **Short stints:** drop stints with fewer than 6 clean laps, since a trend can't be fit to 3 points.
6. **Fuel + track correction:** cars get faster through a race as fuel burns off (they start much heavier) and as the track gains rubber. Left alone, that masks tire wear. The size of the effect is **estimated from each race itself** (section 5) and added back, so every lap is compared on equal terms. If the estimate is too uncertain (Melbourne), a 0.06 s/lap rule of thumb is used instead and flagged.

## 3. Which races and why

I scanned all 21 completed 2026 races (`python src/tire_model.py scan`) and scored each on four criteria:

- **Dry:** rain changes the tires and the physics entirely.
- **All three slick compounds used, in several stints each:** a wear rate per compound needs several independent stints on that compound.
- **Few safety-car / VSC laps:** neutralised laps are thrown away, and they also reset the tires' temperature.
- **A spread of track temperatures:** this lets us check whether hotter tracks wear tires faster (see the polymer note in the README).

**Chosen (decided Nov 27, 2026):**

| Race | Clean laps | Stints S / M / H | SC/VSC laps | Track temp | Why |
|---|---|---|---|---|---|
| **Budapest** (headline) | 1,270 | 18 / 19 / 28 | 35 | 50 °C | Fewest neutralised laps of the season, lots of stints on every compound |
| **Barcelona** | 977 | 9 / 18 / 35 | 93 | 50 °C | Classic high-wear track, many hard stints |
| **Austin** | 936 | 23 / 9 / 18 | 76 | 36 °C | Most soft stints of the four, cooler track |
| **Melbourne** | 743 | 8 / 18 / 21 | 121 | 36 °C | Balanced compound usage, cooler track |

**Left out, and why:**

| Race(s) | Reason |
|---|---|
| Zandvoort, São Paulo | Rain during the race |
| Shanghai, Suzuka, Silverstone | Too few soft-tire stints (0–2) |
| Baku, Marina Bay, Mexico City, Las Vegas | No hard-tire running at all |
| Montréal | Only 2 hard stints (otherwise the coldest race, 18 °C; a candidate if we want a cold-track comparison) |
| Monte Carlo, Kuala Lumpur | Many safety-car laps, few stints on one compound, and Monaco's track barely wears tires |
| Spielberg, Miami, Spa | Usable, but weaker on at least one criterion than the four chosen |
| Monza | The scan flagged 550 of ~1,000 laps as neutralised, which looks like a data or parsing glitch rather than reality. Excluded rather than trusted |
| São Paulo | Besides the rain, it showed every lap on softs and zero safety-car laps, which also looks like a data glitch |

## 4. Stress-testing the model (what a race engineer would poke at)

Each challenge below was tested against the data, not just argued. "Changed the model" means the fix is now in `src/tire_model.py`.

| Challenge | What the data said | Outcome |
|---|---|---|
| **"Cars stuck in traffic aren't showing their tire wear."** | Before the fix, Melbourne's first stints showed tires getting *faster* with age, which isn't physical. | **Changed the model:** laps run less than 1.5 s behind another car are dropped (about a quarter of laps). All wear rates are now positive. |
| **"Your fuel number is a guess, and it moves every wear rate one-for-one."** | True: within a stint, fuel burn and tire age both rise by one per lap, so the data can't separate them there. But a pit stop resets tire age and not the lap count, so the *combined* fuel + track-rubber trend can be estimated: Budapest 0.051 (0.045–0.057), Barcelona 0.057 (0.051–0.063), Austin 0.065 (0.058–0.081) s/lap. | **Changed the model:** each race now uses its data-estimated trend. Melbourne's range is too wide (safety cars), so it uses the 0.06 rule of thumb, flagged as such. Pit windows are re-run at both ends of each range. |
| **"Does a curved 'tire cliff' fit better than a straight line?"** | On held-out drivers, the curve was never more than 0.01 s/lap better or worse. | Kept the straight line (simple first). |
| **"Soft tires take longer to warm up, which is why fresh softs look slow."** | The opposite showed up: the first clean laps on softs are 0.16–0.26 s *faster* than the line, then softs fall behind it by laps 6–8 (a short burst of peak grip). Real warm-up (the weaving) happens on the out-lap, which is excluded. Adding a "peak grip" term didn't predict held-out drivers any better. | Kept the straight line. Fresh-tire pace stays the **least reliable number**, so it isn't headlined, and the compound *order* in the "best plan" isn't trusted. |
| **"Safety cars make stops cheap."** | Melbourne's early stops (laps 10–11) were around a VSC. | Out of scope: unpredictable for real teams too. |
| **"Teams pit early to undercut rivals."** | Barcelona and Melbourne actual stops were earlier than the model's windows. | Out of scope: track position is a strategy decision, not tire wear. |
| **"Drivers manage their tires, so you measure wear *as driven*, not the tire's limit."** | Can't be separated with lap data alone. | Stated as a limitation: the wear rates are "as raced". |

**What held up:**
- The wear model beat "no wear" on held-out drivers in all 4 races, by 27–42%.
- Pit loss measured from lap times matched OpenF1's separately timed pit-lane durations to within about 3 s.
- Budapest favors two stops across the whole fuel range, and 9 of the top 10 drivers stopped twice or more.
- At Austin, a one-stop with the stop around laps 24–31 holds at the central and low fuel trend. The three soft→hard drivers in the top 10 pitted on laps 24–25.

**What's fragile:**
- Which compound to start on. This depends on fresh-tire pace, the weakest number in the model.
- The one-stop vs two-stop call when it's close. Austin's best one-stop beats its best two-stop by only 3.5 s, and at the high end of its fuel range the call flips. Real teams split on it too: in the top 10, 7 drivers one-stopped and 3 two-stopped.

## 5. The methods, in plain English

No neural networks. With about 2,800 clean laps from about 180 tire stints, simple statistics are the right tools, and each one has to earn its place against a simpler baseline.

| Step | Method (plain name) | What it does here |
|---|---|---|
| Wear rate | **Linear regression with one level per stint** (OLS with "fixed effects") | Fits *lap time = stint's own pace + wear rate × tire age*. Each stint gets its own starting level, so only the change *within* a stint teaches the model about wear, and a fast car is never compared with a slow one. One wear rate per compound per race. |
| Uncertainty | **Bootstrap** | Draws the stints again at random, with replacement, 1,000 times and refits. The middle 95% of results is the range. Whole stints are resampled, not single laps, because laps on the same tire set aren't independent. |
| Is it worth it? | **Held-out test** (leave one driver out) | Predicts each driver's laps using only the other drivers' data. Compares a straight-line wear model with "tires don't wear" and with a curved "tire cliff" model. Error is measured in seconds per lap. |
| Fuel + track trend | **Linear regression with one level per driver** | Within a stint, tire age and race lap rise together, so they can't be separated there. A pit stop resets tire age but not the lap count, so comparing a driver's stints before and after a stop separates them. The range comes from resampling whole drivers 300 times. |
| Pit loss | **Direct measurement** | For each green-flag stop: in-lap + out-lap − 2 × the driver's normal lap around then. The median is cross-checked against OpenF1's timed pit-lane durations. |
| Pit window | **Simulation + exhaustive search** | Adds up race time for every legal one- and two-stop plan (two different compounds, no stint longer than tire ages actually seen in the data). The window is every pit lap within 1 s of the best plan. Re-run at both ends of the fuel-trend range. |

## 6. Full results

Wear rate in seconds lost per lap of tire age, with the 95% range. Produced by `python src/tire_model.py model`; stints = independent tire sets behind each estimate.

| Race | Track temp | Soft | Medium | Hard |
|---|---|---|---|---|
| Austin | 36 °C | 0.065 (0.050–0.089), 20 stints | 0.082 (0.073–0.094), 9 | 0.067 (0.049–0.084), 17 |
| Budapest | 50 °C | 0.055 (0.045–0.082), 12 | 0.056 (0.040–0.096), 17 | 0.089 (0.073–0.105), 27 |
| Barcelona | 50 °C | 0.076 (0.057–0.271), 5 | 0.181 (0.154–0.210), 11 | 0.132 (0.115–0.152), 33 |
| Melbourne | 36 °C | 0.095 (0.068–0.227), 6 | 0.040 (0.015–0.088), 7 | 0.069 (0.059–0.083), 18 |

| Race | Held-out error: no wear → wear model | Fuel + track trend (s/lap) | Pit loss (lap times / pit lane) | Model's best plan | At low / high end of trend range |
|---|---|---|---|---|---|
| Austin | 0.483 → 0.331 s (−31%) | 0.065 (0.058–0.081) | 21.1 / 24.2 s | 1 stop, laps 24–31 | 1 stop laps 24–31 / 2 stops |
| Budapest | 0.604 → 0.441 s (−27%) | 0.051 (0.045–0.057) | 22.0 / 22.0 s | 2 stops, laps 20–29 and 41–50 | 2 stops / 2 stops |
| Barcelona | 0.788 → 0.455 s (−42%) | 0.057 (0.051–0.062) | 24.0 / 22.7 s | 2 stops, laps 22–29 and 48–53 | 2 stops / 2 stops (first stop laps 13–18) |
| Melbourne | 0.626 → 0.437 s (−30%) | 0.060 (rule of thumb; data said 0.032, range 0.015–0.099) | 17.3 / 19.0 s (only 7 stops) | 2 stops | 1 stop / 2 stops |

**Reading it honestly:**
- Within a race, compounds often overlap. The one clean pairwise result is **Barcelona: mediums lost 0.18 s/lap vs. hards 0.13**, with ranges that don't overlap.
- Comparisons *across* races are apples-to-oranges, because Pirelli brings different rubber blends to each race and calls them soft/medium/hard for that weekend.

## 7. Limitations and next steps

- **Wear "as driven":** drivers manage their tires, so this measures the wear they chose to accept, not the tire's limit.
- **Clean-air optimum:** the simulator ignores traffic, undercuts and safety cars. It answers "what's best for the tires", not "what's best for the race result".
- **Fresh-tire pace is unreliable,** so the compound *order* in a recommended plan is the weakest output.
- **Live twin (built, section 9):** its wear estimate is still ±0.03 s/lap after 20 laps, because lap times alone are noisy. Tire-temperature data would tighten it.
- **Later: tire temperature and Tg.** Modeling each compound's working window would need tire temperature data, which the public feeds don't include.

## 8. Questions an interviewer might ask

**"Why not machine learning / a neural network?"**
About 180 independent tire stints is far too little for a neural network to beat a straight line, and the held-out test shows a straight line already captures the wear (a curved model was no better). I matched the tool to the data and the question.

**"How do you know the model is any good?"**
Two checks. On drivers it never saw, it cuts lap-time prediction error by 27–42% compared with assuming no wear. And on strategy, it called Budapest a two-stop race (9 of the top 10 stopped twice or more) and put Austin's stop at laps 24–31, where the winner and three others pitted.

**"Where is it wrong?"**
Barcelona: teams pitted about 10 laps earlier than the model says, probably for track position (the undercut), which a tire-only model doesn't see. Melbourne: 8 of the top 10 made their first stop under a safety car or VSC, which makes a stop cheap and can't be predicted.

**"What was the hardest part?"**
Two things. Traffic: cars stuck behind others made tires look like they got *faster* with age, which is impossible, so I filtered to clean-air laps the way teams do. And fuel: fuel burn hides tire wear one-for-one, and the data can't separate the two within a stint. I found that pit stops reset tire age but not the lap count, which let the data estimate the effect instead of me assuming it.

**"How does this apply to a business?"**
It's the age-replacement problem from predictive maintenance. A part wears at a measurable rate, replacing it costs downtime, and the optimum balances the two. Drill bits, pump seals and filters work the same way. The transferable lesson is to find which assumption drives the decision and go get data on it.

**"Why 2026 data and these four races?"**
2026 cars are built to new regulations, so this season is what's relevant. I scanned every race and picked the four that were dry, used all three tire compounds in many stints, had few safety cars and covered a range of track temperatures. The reasoning for each rejected race is in section 3.

**"You switched data sources mid-project?"**
F1 put its timing data behind a paid login in October 2026. I moved to OpenF1, a free republisher of the same data, and verified the switch by loading the same race from both sources: tire data matched on all 974 laps.

## 9. The live twin: a Kalman filter (`src/live_twin.py`)

**The question:** during a race, with only the laps run so far, how fast is *this* tire wearing, and when should we pit?

**How it works, in the language of the [Kalman notes](LEARNING_NOTES.md):**
- **Belief:** for each stint the filter tracks two numbers: the car's pace on a new tire, and the wear rate. Each comes with an uncertainty (a Gaussian).
- **Prior:** before the stint, the wear belief is the average for that compound across the *other three* races, with an uncertainty equal to how much it varied between tracks (at least ±0.03).
- **Predict step:** between laps, the wear rate is allowed to drift slightly (±0.003 s/lap per lap), so the filter can follow a tire that starts to go off.
- **Update step:** each new lap time is fused with the belief by precision-weighting, the same idea as combining two thermometers. Early on, the prior dominates; as laps accumulate, the car's own data takes over.
- **No peeking:** nothing from the race being replayed is used before it happens. The prior and the lap-time noise come from other races, and fuel uses the 0.06 s/lap rule of thumb rather than the trend fitted to the whole race.

**Results (all 4 races, every stint, `python src/live_twin.py`):**

| Forecast error (mean absolute, s) | Last lap repeats (naive) | No prior (live data only) | Prior only (no learning) | **Kalman (prior + live)** |
|---|---|---|---|---|
| Next lap | 0.440 | 0.449 | 0.511 | **0.440** |
| 5 laps ahead | 0.781 | 0.836 | 0.665 | **0.598** |
| 10 laps ahead | 1.109 | 1.398 | 0.805 | **0.746** |

- **Next lap:** the filter only ties "last lap repeats", because consecutive laps are very similar. That's the wrong test for strategy.
- **5–10 laps ahead,** which is what a pit call needs, the filter wins clearly. It is 33% better than the naive forecast and 47% better than learning from scratch.
- **The prior does most of the work;** live learning adds a further 7–10%. At Barcelona it added nothing (0.927 vs. 0.920 s), so learning doesn't always help.
- **Calibration:** 94.3% of lap times fell inside the filter's 95% band.
- **The uncertainty shrinks slowly:** the wear estimate's 95% range is about ±0.07 after 1 lap, ±0.055 after 10 and ±0.033 after 20.

**Live pit call (chart: `notebooks/figures/live_twin.png`):** replaying the Austin winner's (Antonelli) first stint on mediums, then hards to the end, the recommended pit lap moved between 24 and 30 from lap 13 onward. He pitted on lap 24, inside the twin's uncertainty band throughout. The band itself is wide (laps 23–39 at the end), which is the honest message: lap times alone can't pin wear down tightly.

**How this relates to the other "Bayesian" tools:**

| Tool | Same idea | Different job |
|---|---|---|
| **Kalman filter** (used here) | Gaussian belief, updated with each new data point | Tracks a few hidden numbers (pace, wear) that evolve over time, one observation at a time |
| **Gaussian process** | Same Gaussian updating | Learns a whole unknown *curve* (e.g. lap time vs tire age, with no straight-line assumption). A Kalman filter is a special, fast case of a GP for time series. |
| **Bayesian optimization** | Uses a GP as its belief | Decides *where to try next* to find an optimum with few expensive experiments (like a smarter DOE). Here it could search strategy space, but brute force is cheap, so it isn't needed. |

**Interview line:** "The twin starts with what other races taught it and updates after every lap. Ten laps out it forecasts 33% better than a naive model. And it knows how unsure it is, which is the real value of the Bayesian approach for a strategist."
