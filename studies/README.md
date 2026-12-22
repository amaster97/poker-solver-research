# What the earlier runs established

These three studies used larger versions of the engine. Run `python studies/replay.py` from the repository root to check the arithmetic in the released tables. The underlying input ranges, full strategy files and timed binaries are outside this distribution. None of the timings benchmark the Rust CLI in this repository.

## What changed the neural input?

[One more feature](neural.md) distinguishes two river games whose first 2,706 inputs were identical. Recompute a bound on the error of any single prediction, try the three games in Rust and check the reference precision on 40 turns. Training remains open.

## Did a faster logit update meet the speed target?

**No.** We replaced the exponential of a row’s maximum shifted score with its exact value, one. The archived implementations returned identical strategy fingerprints and stopped at the same iterations. With 0.30% pot temperature, the median saving against the previous QRE implementation was **4.94%** across [six paired calls](qre_times.csv).

| River | Mean best-response gain as % of pot | Candidate time / DCFR time |
|---|---:|---:|
| 6♦4♥3♠ K♣2♥ | 0.09535% | 4.98–5.07× |
| K♦9♥2♠ 5♣8♦ | 0.09852% | 5.23–5.28× |

Each player could deviate in the same restricted tree. Both games cleared a 0.25% accuracy limit. All six calls exceeded a 2× time limit. We timed complete calls in three rotated orders per board on a single CPU worker, using 1,500 DCFR iterations as the comparator. Different stopping rules mean this is a comparison of two configurations, with no claim of equal precision. The exploitability figures come from one evaluation per distinct policy. These two 4 BB games are a subset of the [35 rivers](../samples/README.md) and use a different temperature.

## Can more flops make a chart worse?

In one of [two archived games](sampling.csv), yes on the measure we chose. We kept the original 12 flop classes and added 12 randomly drawn classes to the **3 BB open and call** line only. We rebuilt each 100 BB, no-ante chart and priced its actions against a separate chart built with the same line replaced by disjoint held-out draws.

| Game | Held-out draws | Costly play with 12 | With 24 | Change |
|---|---:|---:|---:|---:|
| Dealer, 0/1 blinds | 274 | 2.534% | 1.216% | −1.318 pp |
| SB in position, 0.5/1 blinds | 275 | 0.549% | 1.062% | +0.513 pp |

For each hand class and decision, subtract the value of the candidate mix from the best action value, using the held-out prices for both. Count a loss of at least 0.075 BB as costly. Weight by combinations times the candidate’s two reach probabilities, excluding a reach product below 0.001. Opponent reach uses a combination average and ignores card removal in this particular statistic.

**The denominator matters.** Counting only the acting player’s reach would have suggested improvement in both games. In the second, that diagnostic falls from 18.29% to 17.19%. It also changes which decisions clear the cutoff. The published CSV holds the four aggregate results. The replay checks the changes, without recomputing them from the six original charts.

The percentage counts weighted decisions. It does not estimate losses per hand. Each policy changes its own weights. The two samples do not predict the effect of doubling every line, and they do not validate the [separate preflop grids](../samples/README.md).
