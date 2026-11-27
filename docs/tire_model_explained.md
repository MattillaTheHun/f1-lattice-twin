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
3. **Outliers:** drop laps more than 7% slower than the median of that driver's stint. These catch traffic, mistakes and battles.
4. **Short stints:** drop stints with fewer than 6 clean laps, since a trend can't be fit to 3 points.
5. **Fuel correction:** a car starts with about 100 kg of fuel and gets roughly 0.06 s/lap faster as it burns off. Left alone, that masks tire wear. We add the gain back so every lap is compared "at full-fuel weight". This 0.06 is an assumption, so the results are re-run at 0.03 and 0.09 to show how sensitive they are to it.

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
