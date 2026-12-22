# What’s a river bet worth if nobody makes it?

**1.159 big blinds.** In this heads-up hold’em game, the threat of a river bet wins the whole pot on the turn. We can prove it by hand, then check a Rust postflop solver against the answer.

![A♠ 7♣ 2♦ K♥, 10 BB pot, 45 BB behind. Facing a half-pot bet with no raises, A♦J♣ calls and Q♥Q♠ calls 42.4% if the river must check through. Allow river bets and both fold. 6♦4♦ folds either way.](assets/turn.svg)

Each player has [three equally likely hands](native/examples/turn.json). The out-of-position player (OOP) checks. The player in position (IP) can bet A♥Q♦, 7♦7♥ or 9♣8♣. There’s one bet size and no raising. The diagram shows one equilibrium of each game.

## Check it before running a solver

Here’s a strategy for IP. Bet or call all three hands on the turn. On the river, always bet or call with A♥Q♦ and 7♦7♥. With 9♣8♣, bet two thirds of the time after a check and fold to a bet.

Even if OOP plays every river perfectly, putting in 5 BB with A♦J♣ loses **0.657 BB** on average. Queens and six-four do worse. OOP can guarantee zero by checking and folding. IP gets exactly 10 BB, including the initial pot.

```sh
python native/turn_proof.py
```

[The proof](studies/turn.md) checks all 9 deals × 44 rivers with exact fractions. Forcing a river check-down gives IP **28,885 / 3,267 BB**. The difference is **3,785 / 3,267 BB**.

## How much would the shortcut cost a player?

Changing the game and following its advice are two different experiments. Solve the cheaper game. Restore river betting, fix **one seat’s turn strategy** at a time and solve again. Both players can adapt on every river.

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
