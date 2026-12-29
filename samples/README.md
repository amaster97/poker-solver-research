# What changes a hand’s value?

[Main README](../README.md) · [Rust postflop solver](../native/README.md) · [Full-range river example](../README.md#try-a-full-range-river) · [River value-net prep](../studies/neural.md) · [River QRE study](../studies/river.md)

On 35 rivers, removing the option to bet moved hand values more than switching from discounted CFR to 1% logit QRE. That held for both players on every board.

The [preflop grids](#how-often-does-a-limp-go-unraised) below assume a river check-down. They use a separate set of games, so the 35 rivers give us no estimate of the error in those grids.

Run `python samples/replay.py` to [recheck the arithmetic](replay.py) from the CSVs. Regenerating the original strategies requires additional code and inputs outside this release.

## Keeping the option to bet

![For all 70 observations, the change from removing river betting exceeds even the largest change from switching to 1% QRE. Median changes are 0.4808, 0.0252 and 0.0054 BB for check-down, QRE and earlier stopping respectively.](river_change.png)

| Alternative to 20,000-step DCFR | Median absolute change | Board-seat comparisons outside limits |
|---|---:|---:|
| Remove river betting | 0.4808 BB | 70 of 70 |
| Agent logit QRE at 1% | 0.0252 BB | 17 of 70 |
| DCFR with the earlier stop | 0.0054 BB | 1 of 70 |

We counted a comparison as outside the limits if less than 90% of legal deal weight was within 0.075 BB of the reference or less than 99% was within 0.3 BB. The CSV columns ending in `within_075` and `within_300` give these fractions. Even when the median change is small, some hands can move substantially.

The smallest change from skipping betting was **0.147 BB**. The largest from switching to 1% QRE was **0.087 BB**. Each dot shows the mean absolute change in hand value for one player on one river, weighted by the probability of each legal deal. The horizontal axis uses a log scale.

[The 70 observations](river_values.csv) cover seven turn boards with five river cards each, both seats, a 4 BB pot and 98 BB behind after two streets checked through. The betting tree offered 25%, 32.5%, 75% and 150% of pot, a 3× raise and all-in. Each comparison uses the same 20,000-iteration discounted CFR (DCFR) reference. The earlier stop capped DCFR at 1,500 iterations.

These rivers share turn histories. The comparison measures changes in estimated hand values. It gives no win-rate estimate. Ranges came from GTO Wizard strategy exports. The CSV contains summary statistics from our evaluations and omits the external ranges and policies.

## How often does a limp go unraised?

In this 100 BB chart, the small blind limps on **58.746%** of deals. Given a limp, the big blind checks **61.035%** of the time. So **35.856%** of all deals go limp–check.

![Two 13 by 13 strategy grids at 100 BB. The small blind opens on the left and the big blind responds to a limp on the right.](preflop.svg)

Those percentages account for all 1,624,350 legal ordered pairs of private hands. Multiplying the two unconditional frequencies gives 36.018%. That shortcut lets both players hold the same card.

**How we built the chart.** These grids show two decisions from one intermediate chart. We estimated how much of the caller’s showdown equity they could realize by solving flop and turn betting on 12 equally weighted flops per sampled preflop line. After turn betting, we averaged showdown payoffs over the 44 legal rivers for each pair of hands. **Neither player could bet the river.**

For a caller with showdown equity `q` and realization factor `R`, the estimated payoff is `pot × R × q − caller contribution`. The raiser gets the remaining share less their contribution. At an all-in there is no future betting, so `R = 1`.

Equal starting weights on flops still require card removal. Within each matchup we separated flops showing a caller rank from those missing both, then recombined them at the matchup’s hit probability. We pooled the resulting hand values and equities by line family, position and hand class, weighting by compatible mass and pot. The fit uses a ratio of those sums and averages two rounds of estimates. The [sampling study](../studies/README.md) shows why a larger panel still needs a check at the decision level.

The [small blind](sb_open.csv) acts first preflop and plays in position postflop. The [big blind](bb_vs_limp.csv) responds to a limp. Both files contain all 169 starting hands from a heads-up game with 0.5/1 blinds and no ante. We ran 25,000 preflop DCFR iterations with the fitted values held fixed. A raise size is the total contribution in BB.

For each hand, `p_*` gives average action frequencies, `ev_*_bb` gives action values and `ev_bb` gives their weighted mean. EV is net of contributions from the start of the hand. The small blind loses 0.5 BB by folding.

**Why does the small blind limp aces here?** This fit prices a limp at 5.945 BB and a min-raise at 5.861 BB. We haven’t established whether that ordering survives a larger flop sample or river betting. Treat the grids as an example of how the model affects preflop play.
