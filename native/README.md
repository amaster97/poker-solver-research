# Solving a postflop subgame

Run all commands from the repository root, using Rust 1.85 or later. The native solver works without Python.

```sh
cargo build --release --locked --manifest-path native/Cargo.toml
native/target/release/postflop native/examples/turn.json --dcfr 1000
native/target/release/postflop native/examples/turn.json --dcfr 1000 --checkdown-river
native/target/release/postflop native/examples/turn.json --dcfr 1000 --lock-turn ip
native/target/release/postflop native/examples/turn.json --dcfr 1000 --lock-turn oop
```

## Four games, two questions

First, solve the turn allowing river bets. Repeat with a forced river check-down. Both players can change how they play the turn. The difference in game values measures the effect of a **rule change**. For the supplied example you can [calculate both values exactly](../studies/turn.md).

Next restore river betting. Fix only IP’s turn probabilities to the check-down solution and solve everything else. Repeat for OOP. This measures the cost of **using the turn policy**, allowing both seats to adapt on every river. Each command regenerates its source policy at the same iteration count, including decisions rarely reached. The resulting loss is specific to this finite-iteration policy.

Let `P` be the initial pot, `V` the value to IP and `Bᵢ` each seat’s best reply to the other’s current policy. Values include chips won from the initial pot and subtract new contributions. The two on-policy values sum to `P`. Therefore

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

The flop and turn paths retain pairwise showdown counts for every runout. The [tree builder](src/tree.rs) refuses over 300,000 nodes or four million hand-action entries. A large menu may hit these limits with only two hands. The [wide river](src/terminal.rs) uses sorted strengths and blocker subtraction. Both paths use the same [alternating DCFR walk](src/dcfr_vector.rs) with α = 1.5, β = 0 and γ = 2. The default run uses [agent logit QRE](src/qre_vector.rs) at 1% of the pot at each decision, including the bet faced.

```sh
native/target/release/postflop native/examples/flop.json --dcfr 2
native/target/release/postflop native/examples/wide.json --dcfr 200
native/target/release/postflop native/examples/river.json --tau 0.01 --json > result.json
```

Two flop iterations exercise the tree and leave a large best-response gap. Increase the count and read the gap before interpreting a policy. See [the river example](../studies/river.md) for logit payoffs, residuals and the independent Newton checks.

## Inspect a profile

- `seats[p].hands` lists each holding’s normalized deal weight, profile value, best-response value and value if both players check every remaining street. This last number differs from re-solving a turn with river checks.
- Each public decision lists the actor, actions, current pot, `locked` flag and strategy rows. `hand_indices` points into that seat’s root hand list. A later card can eliminate hands. QRE also returns log probabilities and conditional action values.
- A Python information-set key is the sorted holding plus `key_suffix`. The root board is sorted, so `As7c2dKh` prints as `2d7cKhAs`. When a flop is the root, the turn and river reveals remain distinguishable. Histories use `/` between streets, `x` check, `f` fold, `c` call, `A` shove, `b` plus chips bet and `r` plus total chips contributed since the start of the hand.
- `exploitability_bb` is the mean best-response gain, with any listed constraint in force. QRE’s `worst_residual` is a probability difference under a fresh logit response.

## Check the implementation

```sh
cargo test --release --locked --manifest-path native/Cargo.toml
python -m native.check_streets
python -m native.check
```

Install the [Python dependencies](../README.md) for the two replays. Rust [enumerates public cards](src/runout.rs), excluding impossible private deals at the leaves. The [Python replay](check_streets.py) deals the private cards first and draws from each remaining deck. Both choose one [best action](src/value.rs) for a hand across all compatible hidden holdings. The replay compares legal menus, information sets, pot sizes, probabilities of private hands, per-hand values and best responses, including both constrained games. It checks the exported policies without reproducing each training update.

**A hand calculation.** In [this 2 BB pot](examples/weighted.json) the first player holds Q♥J♥ one time in five and Q♠J♠ otherwise, against T♣T♦. On A♥K♥2♥7♣ the flush wins every river and the other hand wins 8 of 44. Fix both players to check first, then fold for OOP and call for IP when facing a shove. With 1 BB behind, OOP’s best response can wait and shove winning rivers. It earns `3 × (1/5 + 4/5 × 8/44) = 57/55` BB. With river bets removed, OOP shoves only the flush on the turn and earns `3/5 + 4/5 × 2 × 8/44 = 49/55` BB. [The Rust test](src/tests.rs) checks both values. These are responses to a prescribed opponent.
