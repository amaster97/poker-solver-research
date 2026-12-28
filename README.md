# A Rust postflop solver for heads-up hold’em

Supply both players’ ranges and bet sizes to solve a flop, turn or river. Here we use the engine to measure what a player gives up by following turn advice from a solver that skips river betting. [Engine and input format](native/README.md)

## How river betting changes a turn decision

On A♠ 7♣ 2♦ K♥, pocket queens face a bet of 5 big blinds (BB) into 10. In one equilibrium they call **42.4%** when both players must check the river. Allow river bets and queens fold. Following the check-down solver’s turn strategy across the defender’s **whole range** costs about **0.56 BB per deal** in this game.

![A♠ 7♣ 2♦ K♥, 10 BB pot, 45 BB behind. Facing a half-pot bet with no raises, A♦J♣ calls and Q♥Q♠ calls 42.4% if the river must check through. Allow river bets and both fold. 6♦4♦ folds either way.](assets/turn.svg)

Each player has three equally likely hands. The out-of-position player (OOP) checks. The player in position (IP) can bet A♥Q♦, 7♦7♥ or 9♣8♣. Both games use a half-pot bet and allow no raises. [Game inputs](native/examples/turn.json)

## Measure the cost against best play

Solve the turn with the river forced to check through. Restore river betting, keep **one seat’s turn decisions** fixed at those frequencies, and solve again. The opponent can adjust immediately. Both players can adapt on every river. Repeat with the other seat fixed.

```sh
cargo build --release --locked --manifest-path native/Cargo.toml
python -m native.compare
```

| Whose turn strategy is fixed? | Loss against optimal play |
|---|---:|
| IP | 1.2654–1.2657 BB |
| OOP | 0.5637–0.5649 BB |
| Mean of the two experiments | 0.9145–0.9153 BB |

These [best-response bounds](native/README.md) are rounded outward from the 1,000-iteration discounted CFR runs. They apply to the two turn strategies from this run, including their rarely reached decisions. Other policies and bet menus can give different costs.

## Check the game values by hand

The small ranges let us check all nine deals and 44 rivers per deal with exact fractions. Consider an IP strategy that bets or calls every turn hand. On the river, IP bets or calls with A♥Q♦ and 7♦7♥. With 9♣8♣, IP bets two thirds of the time after a check and folds to a lead. Against that strategy even A♦J♣ loses 0.657 BB on average by putting in 5 BB on the turn. OOP does best by checking and folding. IP’s game value is the 10 BB pot.

Forcing a river check-down gives IP 28,885 / 3,267 BB. Allowing river bets therefore increases IP’s **game value by 1.159 BB**. The Python proof uses only the standard library. [Exact calculation](studies/turn.md)

```sh
python native/turn_proof.py
```

## Try a full-range river

On T♦ 9♦ 4♠ 2♣ J♥, give each seat all **1,081 legal hands** with equal starting weights. Half-pot and pot-sized bets, a 3× raise and all-in give 20 public decisions. After 200 discounted CFR iterations, switching one player’s river strategy to a best response gained **0.0117 BB** on average across the two seats in a 10 BB pot. Add `--json` to inspect the action frequencies for each hand. [River inputs](native/examples/wide.json)

```sh
native/target/release/postflop native/examples/wide.json --dcfr 200
```

## Explore the code

- [Rust postflop solver](native/README.md) · Change the ranges or bet sizes. Solve from a flop, turn or river. The engine accepts up to 32, 128 and 1,081 hands per seat respectively, subject to tree size.
- [Three ways to solve a logit equilibrium](studies/river.md) · Why pocket threes call as often as two pair, and how a residual of 10⁻¹⁵ can hide a 25.6 percentage point error.
- [Two games, 2,706 identical neural inputs](studies/neural.md) · A minimum bet broke scale invariance. Rebuild the three examples and check the error floor on the stored labels. Training remains open.
- [35 rivers and two preflop grids](samples/README.md) · Inspect the samples, including the river approximation behind the grids. [Earlier experiments](studies/README.md) cover flop sampling and a missed speed target.

Use Rust 1.85+ and Python 3.11+. The proof needs only standard Python. The comparison also needs the Rust binary. For independent deal-by-deal pricing and the test suite, run from this checkout in a virtual environment.

```sh
python -m pip install ".[test]"
python -m native.check_streets
python -m native.check
python -m pytest -q
cargo test --release --locked --manifest-path native/Cargo.toml
```

[Noncommercial source license](LICENSE) · [Attribution](NOTICE.md)
