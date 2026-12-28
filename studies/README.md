# River values, QRE runtime and flop sampling

These studies used larger versions of the solver. The timings below belong to those builds. Run `python studies/replay.py` from the repository root to check the calculations in the tables. Repeating the original runs would also require the full ranges, strategies and binaries.

## Why the river model needs the pot size

A 15% bet is legal in an 8 BB pot. In a 4 BB pot, the 1 BB minimum pushes it up to 25%. Our first design gave a value network identical inputs for both games. [Reproduce the example](neural.md) and see how we’d test a trained model on 40 turns.

## How fast was river QRE?

We wanted QRE to take at most twice as long as DCFR. Even after a speedup, it took **4.98–5.28×** as long on two rivers.

The change saved one exponential per row. After subtracting the largest score from every score, we know the largest term contributes `exp(0) = 1`. At a temperature of 0.30% of the pot, this saved a median **4.94%** over the earlier QRE implementation in [six paired runs](qre_times.csv). Both versions stopped at the same iterations and returned matching strategy fingerprints.

| River | Mean best-response gain as % of pot | Updated QRE time / DCFR time |
|---|---:|---:|
| 6♦4♥3♠ K♣2♥ | 0.09535% | 4.98–5.07× |
| K♦9♥2♠ 5♣8♦ | 0.09852% | 5.23–5.28× |

Both QRE strategies met our 0.25% limit on mean best-response gain within the same betting tree. We evaluated each distinct strategy once. For timing, we ran all three configurations in three different orders per board on one CPU worker. DCFR ran for 1,500 iterations. QRE used its own stopping rule, so precision can differ. These two 4 BB pots also appear in the [35-river study](../samples/README.md), which used a different temperature.

## Can more flops make a chart worse?

Doubling the sample reduced costly decisions in one game and increased them in the other. We changed just one line in [two 100 BB, no-ante games](sampling.csv), a **3 BB open followed by a call**. We kept the original 12 flop classes and added 12 drawn at random. For each game we used a separate set of held-out flops to price the actions in both versions of the chart.

| Game | Held-out draws | Costly play with 12 | With 24 | Change |
|---|---:|---:|---:|---:|
| Dealer, 0/1 blinds | 274 | 2.534% | 1.216% | −1.318 pp |
| SB in position, 0.5/1 blinds | 275 | 0.549% | 1.062% | +0.513 pp |

We counted a decision as costly if the chart’s mix gave up at least 0.075 BB against the best action at the held-out prices. We weighted each decision by the number of hand combinations and the probability that both players took the actions leading to it. We excluded reach products below 0.001. For this statistic, we averaged opponent reach over combinations and ignored card removal.

**The denominator matters.** Counting only the acting player’s reach would have suggested improvement in both games. In the second, that diagnostic falls from 18.29% to 17.19%. It also changes which decisions clear the cutoff. The published CSV holds the four aggregate results. The replay checks the changes, without recomputing them from the six original charts.

The percentages describe the share of weighted decisions that crossed the threshold. Each strategy changes its own weights. These two examples leave open what happens if we double the sample on every line or apply the change to the [separate preflop grids](../samples/README.md).
