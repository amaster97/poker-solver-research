# Solving a postflop subgame

Build the solver with Rust 1.85 or later, then solve the same turn four ways. Run the commands from the repository root. You’ll only need Python for the independent checks.

```sh
cargo build --release --locked --manifest-path native/Cargo.toml
native/target/release/postflop native/examples/turn.json --dcfr 1000
native/target/release/postflop native/examples/turn.json --dcfr 1000 --checkdown-river
native/target/release/postflop native/examples/turn.json --dcfr 1000 --lock-turn ip
native/target/release/postflop native/examples/turn.json --dcfr 1000 --lock-turn oop
```

## Four games, two questions

**What is the option to bet worth?** The first two runs let both players choose their turn strategies. One allows river bets, the other forces a check-down. Subtract the two game values to measure the effect of the rule change. For this example you can [calculate both values exactly](../studies/turn.md).

**What does the shortcut cost a player?** The last two runs restore river betting. Each `--lock-turn` command first solves the check-down game for the requested number of iterations. It then fixes the selected player’s turn frequencies, even at rarely reached decisions. The opponent can adjust on the turn and both players can adjust on the river. The measured loss applies to that particular turn strategy.

### Reading the bounds

Let `P` be the initial pot, `V` its game value to the in-position player (IP), and `B_IP` and `B_OOP` the values each player can earn by best responding to the other’s current strategy. We count winnings from the initial pot and subtract new contributions. Since the two players’ payoffs sum to `P`, their best responses give the following bounds.

```text
P − B_OOP ≤ V ≤ B_IP
width = B_IP + B_OOP − P = 2 × mean unilateral gain
```

In each fixed game the best reply respects the constraint. Call the two IP game values `Vᵢ` (IP fixed) and `Vₒ` (OOP fixed). IP's loss is `V − Vᵢ` and OOP's loss is `Vₒ − V`. **The unrestricted value cancels** in the mean, `(Vₒ − Vᵢ)/2`. [The comparison](compare.py) subtracts opposite interval endpoints. These numerical bounds assume correct evaluation of the given trees. They exclude floating-point roundoff and any error from the choice of ranges or bet menu.

## Change the game

Edit a copy of the [turn](examples/turn.json) or [river](examples/river.json) game. The two players have equal stacks, equal contributions to the starting pot and no rake. One big blind (BB) is 100 chips.

| Field | Meaning |
|---|---|
| `board` | Three, four or five distinct cards. Ranks run from `2` through `A`, suits are `shdc`. Use `T` for ten. |
| `ip`, `oop` | In position (seat 0) and out of position (seat 1). OOP acts first. Supply `"uniform"` on the river or a list of `[hand, positive weight]` pairs. |
| `pot_bb`, `stack_bb` | Starting pot and chips **behind** per player, in BB. The pot must split evenly in whole chips. |
| `bets` | One to five fractions of the pot. The minimum bet is 1 BB. |
| `raises`, `max_raises` | Up to five multiples of the previous total bet on this street and up to three ordinary raises after the opening bet. Use `[]` and `0` to disable them. |
| `all_in` | Offer a separate shove, even at the ordinary raise cap. Set this to `false` as well for a strict bet–call game. |

The tree rounds fractional amounts to whole chips, ties to even. It removes duplicate sizes and ordinary sizes that leave at most 1 BB behind. It enforces the minimum raise. Each hand must have a legal opponent. An ordered deal has probability proportional to the product of the weights if the cards are disjoint and zero otherwise.

## What fits

| Starting board | Hands per seat | Method |
|---|---:|---|
| [Flop](examples/flop.json) | Up to 32 | Vector DCFR |
| [Turn](examples/turn.json) | Up to 128 | Vector DCFR |
| [River](examples/wide.json) | Up to 1,081 | Vector DCFR or logit QRE |

The [tree builder](src/tree.rs) caps a game at 300,000 nodes or four million hand-action entries. A large bet menu can hit these limits even with two hands. Try fewer sizes or a lower raise cap if the tree is too large.

Flop and turn solves store showdown counts for each pair of hands and runout. The [river evaluator](src/terminal.rs) sorts hands by strength and subtracts blocked combinations. Both use the same [alternating DCFR updates](src/dcfr_vector.rs) with α = 1.5, β = 0 and γ = 2. On the river, omitting `--dcfr` selects [agent logit QRE](src/qre_vector.rs). Its default temperature is 1% of the pot at each decision, including any bet faced.

```sh
native/target/release/postflop native/examples/flop.json --dcfr 2
native/target/release/postflop native/examples/wide.json --dcfr 200
native/target/release/postflop native/examples/river.json --tau 0.01 --json > result.json
```

The two-iteration flop example is a quick way to inspect the tree. It leaves a large best-response gap. Increase the iteration count and check the gap before drawing conclusions about play. See [the river example](../studies/river.md) for logit payoffs, residuals and the independent Newton checks.

## Read the JSON output

- `seats[p].hands` lists each holding’s normalized deal weight, profile value, best-response value and value if both players check every remaining street. This last number differs from re-solving a turn with river checks.
- Each public decision lists the actor, actions, current pot, `locked` flag and strategy rows. `hand_indices` points into that seat’s root hand list. A later card can eliminate hands. QRE also returns log probabilities and conditional action values.
- A Python information-set key is the sorted holding plus `key_suffix`. The root board is sorted, so `As7c2dKh` prints as `2d7cKhAs`. When a flop is the root, the turn and river reveals remain distinguishable. Histories use `/` between streets, `x` check, `f` fold, `c` call, `A` shove, `b` plus chips bet and `r` plus total chips contributed since the start of the hand.
- `exploitability_bb` averages how much each player could gain by switching to a best response, respecting any locks. QRE’s `worst_residual` measures the largest change in an action probability under a fresh logit response.

## Check the implementation

```sh
cargo test --release --locked --manifest-path native/Cargo.toml
python -m native.check_streets
python -m native.check
```

Install the [Python dependencies](../README.md#verify-the-results) for the two replays. Rust [enumerates public cards](src/runout.rs) and excludes impossible private deals at the leaves. The [Python replay](check_streets.py) deals the private cards first and draws from each remaining deck. Both choose one [best action](src/value.rs) for a hand across all compatible hidden holdings. The replay compares legal actions, information sets, pot sizes, probabilities of private hands, per-hand values and best responses for the exported strategies, including both locked games.

**A hand calculation.** In [this 2 BB pot](examples/weighted.json) the first player holds Q♥J♥ one time in five and Q♠J♠ otherwise, against T♣T♦. On A♥K♥2♥7♣ the flush wins every river and the other hand wins 8 of 44. Fix both players to check first, then fold for OOP and call for IP when facing a shove. With 1 BB behind, OOP’s best response can wait and shove winning rivers. It earns `3 × (1/5 + 4/5 × 8/44) = 57/55` BB. With river bets removed, OOP shoves only the flush on the turn and earns `3/5 + 4/5 × 2 × 8/44 = 49/55` BB. [The Rust test](src/tests.rs) checks both values. These are responses to a prescribed opponent.
