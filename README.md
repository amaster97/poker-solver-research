# A Rust postflop solver for heads-up no-limit hold’em

Give the solver a board, two ranges and a set of bet sizes. It returns action frequencies and expected values for each hand. You can solve from the flop, turn or river with discounted CFR (DCFR) and compare it with agent logit quantal response equilibrium (QRE) on the river.

[Game inputs and limits](native/README.md) · [35-river study](samples/README.md) · [River value-net prep](studies/neural.md) · [River QRE example](studies/river.md) · [Noncommercial license](LICENSE)

## What skipping river betting costs across 35 full-range rivers

When solving deep preflop or turn trees on a laptop, a common shortcut to save memory and runtime is to stop at the turn and evaluate rivers by showdown equity (forced check-down). Across [70 board-seat observations](samples/river_values.csv) (35 rivers × 2 seats, 4 BB pot, 98 BB behind), removing river betting moved hand values far more than stopping DCFR early or switching to 1% logit QRE.

![For all 70 observations, the change from removing river betting exceeds even the largest change from switching to 1% QRE. Median changes are 0.4808, 0.0252 and 0.0054 BB for check-down, QRE and earlier stopping respectively.](samples/river_change.png)

| Alternative to 20,000-step DCFR | Median absolute change | Board-seat comparisons outside limits |
|---|---:|---:|
| Remove river betting | 0.4808 BB | 70 of 70 |
| Agent logit QRE at 1% | 0.0252 BB | 17 of 70 |
| DCFR with the earlier stop (1,500 iters) | 0.0054 BB | 1 of 70 |

Every check-down observation shifted EVs more than the largest 1% QRE shift (**0.147 BB min** vs. **0.087 BB max**), with zero overlap. Run `python samples/replay.py` to recheck all counts and medians from the CSV, read the [full 35-river breakdown and preflop grids](samples/README.md), or see the [pre-training river value-network study](studies/neural.md).

## Try a full-range river

On T♦ 9♦ 4♠ 2♣ J♥, each seat gets all **1,081 legal hands** with equal starting weights. The [betting tree](native/examples/wide.json) has 20 decisions, with half-pot and pot-sized bets, a 3× raise and all-in. Build and run with Rust 1.85+:

```sh
cargo build --release --locked --manifest-path native/Cargo.toml
native/target/release/postflop native/examples/wide.json --dcfr 200
```

After 200 iterations, how much could one player gain by switching to a best response? In our run the answer averaged **0.0117 BB** across the two seats in a 10 BB pot. Add `--json` to inspect individual hands.

## How river betting changes a turn decision

On A♠ 7♣ 2♦ K♥, pocket queens face a bet of 5 big blinds (BB) into 10. If the river must check through, queens call **42.4%** of the time in one equilibrium. Allow river betting and queens fold.

![A♠ 7♣ 2♦ K♥, 10 BB pot, 45 BB behind. Facing a half-pot bet with no raises, A♦J♣ calls and Q♥Q♠ calls 42.4% if the river must check through. Allow river bets and both fold. 6♦4♦ folds either way.](assets/turn.svg)

The example is small enough to solve by hand. Each player has three equally likely hands. The out-of-position player (OOP) checks. The player in position (IP) holds A♥Q♦, 7♦7♥ or 9♣8♣. The only bet size is half the pot, with no raises. [Edit this game](native/examples/turn.json)

## Measure the cost against best play

Skipping river betting makes the tree smaller. How much does it cost to take that solver’s advice into a game where both players can bet the river?

First solve the turn with a forced river check-down. Then restore river betting, lock **one player’s turn strategy** across their whole range and solve again. The opponent can adjust immediately. Both players can adapt on every river. Repeat with the other seat locked.

Run the comparison from the repository root with Rust 1.85+ and Python 3.11+:

```sh
cargo build --release --locked --manifest-path native/Cargo.toml
python -m native.compare
```

| Whose turn strategy is fixed? | Loss per deal against optimal play |
|---|---:|
| IP | 1.2654–1.2657 BB |
| OOP | 0.5637–0.5649 BB |
| Mean of the two experiments | 0.9145–0.9153 BB |

These [best-response bounds](native/README.md#four-games-two-questions) are rounded outward from the 1,000-iteration runs. They measure the cost of each seat’s entire turn strategy in this game, including rarely reached decisions. Changing the ranges, bet sizes or strategy can change the result.

## Check the game values independently

Free both players to adjust on the turn and the question changes. How much is the option to bet the river worth to IP? The [Python proof](native/turn_proof.py) checks all nine deals and 44 rivers per deal using exact fractions and only the standard library.

IP can secure the full 10 BB pot with river betting. Against one IP strategy, even A♦J♣ loses 0.657 BB on average by putting in 5 BB on the turn. OOP does best by checking and folding. With a forced check-down, IP’s value falls to 28,885 / 3,267 BB, a difference of **1.159 BB**. [Work through the proof](studies/turn.md)

```sh
python native/turn_proof.py
```

## Explore the code

- [Rust engine](native/README.md) · Up to 32 hands per seat on the flop, 128 on the turn and 1,081 on the river, subject to tree size.
- [Three ways to solve a logit equilibrium](studies/river.md) · See how solving the wrong equation to a residual of 10⁻¹⁵ can leave an action frequency off by 25.6 percentage points.
- [Two games, 2,706 identical neural inputs](studies/neural.md) · Reproduce a problem caught before training a river value network (1 BB minimum changing legal bets across equal SPRs) and inspect the 40-turn reference set.
- [35 rivers and two preflop grids](samples/README.md) · Inspect how the river approximation affects hand values and see two decisions from one starting chart. [Earlier experiments](studies/README.md) cover flop sampling and QRE runtime.

## Verify the results

Rust deals the public cards first. The [Python check](native/check_streets.py) starts with each legal pair of private hands, then deals the remaining cards. It checks hand values and best responses, including the two locked strategies.

After building the Rust binary, run the checks from the repository root in a Python virtual environment.

```sh
python -m pip install ".[test]"
python -m native.check_streets
python -m native.check
python -m pytest -q
cargo test --release --locked --manifest-path native/Cargo.toml
```

The Rust traversal and terminal evaluation adapt an MIT-licensed river solver. The [noncommercial license](LICENSE) permits research, personal study, modification and free sharing of the original work under its terms. Commercial products, paid services and resale require separate permission. [Upstream credits and licenses](NOTICE.md)
