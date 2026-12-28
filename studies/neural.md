# Two different games had the same neural input

Before training a river value network, we found two spots where **all 2,706 inputs matched**. For K♠4♠, the solver’s target values differed by **2.63% of the pot**. A 15% bet hit the one-big-blind minimum in only one of the two spots.

![On 2♠5♥8♦9♣K♦, a 15% menu bet becomes 25% of a 4 BB pot and stays at 15% in 8 and 16 BB pots. Across 60 archived targets, the largest normalized gap between 4 and 8 BB was 2.63% of the pot for K♠4♠. All 60 matched between 8 and 16 BB.](../assets/river_bet_scale.png)

## Why starting stack depth matters

In these unraked heads-up games, each player has contributed half the pot. At a fixed starting stack, the stack-to-pot ratio (SPR) tells us the pot size in big blinds. For example, at 100 BB and an SPR of 24.5, the pot is `100 / (24.5 + 0.5) = 4 BB`. At 200 BB the same SPR gives an 8 BB pot.

We kept the board and both seeded ranges of 30 hands fixed and varied starting stacks from 100 to 200 to 400 BB. The proposed network would predict each hand’s value as a fraction of the pot. Adding `1 BB / pot` to its inputs lets it distinguish the three games. [Reproduce the comparison](scale.py)

| Pot | Behind | Smallest legal menu bet | IP K♠4♠ value / pot |
|---:|---:|---:|---:|
| 4 BB | 98 BB | 1 BB (25%) | 1.330918 |
| 8 BB | 196 BB | 1.2 BB (15%) | 1.304618 |
| 16 BB | 392 BB | 2.4 BB (15%) | 1.304618 |

K♠4♠ had the largest absolute change among [60 positive-weight hand values](scale.csv). A value above one is possible because a player can win additional bets. The last two sets of normalized labels match at stored precision.

## A lower bound before training

The original inputs were the two normalized ranges (2 × 1,326), 52 board indicators, stack behind divided by pot plus stack, and the first player’s seat. With identical inputs, a deterministic network must return the same prediction `y` for both labels `a` and `b`. At least one of `|y − a|` and `|y − b|` must be at least `|a − b| / 2`. For the first two K♠4♠ labels the floor is **1.315% of the pot**.

```sh
python studies/scale.py
# Optional, after building the native solver
python studies/scale.py --binary native/target/release/postflop
```

[The script](scale.py) reconstructs all features, checks the pot accounting over 825 compatible deals and compares the labels. The second command solves the three games again. The original runs used 1,000 DCFR iterations, bets of 15%, 33%, 75% and 150%, one 3× raise and all-in.

**Fresh replay.** On the Rust build tested here the largest 4-to-8 BB shift was **2.5793% of the pot**, compared with **2.6300%** in the archive. Both 8-to-16 BB shifts were zero at the printed precision. Individual fresh values differed from their archived labels by up to **0.1038% of the pot**. We checked the cards, weights and bet menu. The earlier engine grouped hands by starting class. This one consumes them in the order of the CSV and rescales the weights per seat. We haven’t isolated the cause of the numerical difference.

**Limit.** The inequality applies to two stored solver labels, for one hand. It gives no lower bound on average network error. Even the two [root value intervals](scale_games.csv) overlap. We cannot infer the exact equilibrium value of this hand from a small root gap. The new input distinguishes these games without guaranteeing accurate predictions.

## Would a learned river value beat checking down?

**Open.** We can measure the precision of the reference solver. The network has yet to face that test.

A turn solver would average river predictions over each private deal’s 44 legal rivers. We would test the resulting turn strategy by [fixing one seat at a time](../native/README.md) in a game that allows river bets. You can already [run this test with a forced river check-down](../README.md#measure-the-cost-against-best-play) as the shortcut. It measures what each player gives up by following the cheaper turn strategy.

We solved [40 preselected turns](reference.csv) with river betting, before looking at any network predictions. Six flop groups, three pot types, 100–200 BB starting stacks. For each game, the two best replies put lower and upper bounds on the in-position game value. The width in BB is twice the mean unilateral gain, or `2 × pot × exploitability_pct / 100`.

| DCFR iterations | Positions | Median width | Largest width |
|---:|---:|---:|---:|
| 1,000 | 40 | 0.011749 BB | 0.023940 BB |
| 2,000 | 40 | 0.003552 BB | 0.010345 BB |
| 16,000 | 7 | 0.000059 BB | 0.000237 BB |

The seven deeper solves cover **one flop** and only pots above 41.67 BB. The widths bound root values within these games. They say nothing about individual hand errors, other flops or strategy quality outside the tree.

**A hypothetical close call.** A prediction 0.070 BB from the widest 2,000-step reference might still exceed a 0.075 BB target. The [decision rule](replay.py) leaves it undecided. A more precise reference could settle it.

Generation logs recorded 240 chunks of 500 raw examples. Access to those 120,000 records ended before we could verify the usable set or train this candidate. There are no trained weights, network accuracy estimates or speedups here. The table records reference precision only.

From the repository root, `python studies/replay.py` recomputes the widths from the archived percentages. The rows preserve flop group membership and omit the private ranges. The three scale examples above were separate development fixtures.
