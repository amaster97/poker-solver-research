# Why do pocket threes call as often as two pair?

Facing a pot-sized bet, pocket threes, pocket eights and two pair (tens and nines) all call **57.25%** of the time in this river game. The explanation lies in which hands the bettor can hold.

![On T♦ 9♦ 4♠ 2♣ J♥ facing 10 BB into 10 BB, T♠9♠, 8♠8♣ and 3♦3♣ each call 57.25%. They all beat A♦6♦ and 7♠6♠ and lose to K♥Q♣, J♣T♥ and 4♣4♥.](../assets/river.svg)

Each player has [five possible hands](../native/examples/river.json). All three bluff catchers beat A♦6♦ and 7♠6♠ and lose to the other three holdings. Each leaves every hand in the bettor’s range available. The payoff from calling is identical for all three, so the logit model gives them the same call frequency.

**Change one card.** Give the bettor [8♠6♠ in place of 7♠6♠](../native/examples/blocker.json). Now 8♠8♣ rules out a bluff and almost always folds.

Why do the other two hands start calling more often? Hold the bettor’s frequencies fixed and threes and two pair still call 57.25%. Let both players adjust and those hands win against 37.34% of bets, up from 33.53%. They **both call 99.76%**.

## Play both games

Run from the repository root. Both games are constructed examples with one pot-sized bet and no raises.

```sh
cargo build --release --locked --manifest-path native/Cargo.toml
native/target/release/postflop
native/target/release/postflop native/examples/blocker.json
```

The [Rust engine](../native/README.md) updates every hand at a decision together. Try [all 1,081 hands per seat](../native/examples/wide.json) with `native/target/release/postflop native/examples/wide.json --dcfr 200`. Use `--json` to inspect every decision, hand value and best response.

## Where 57.25% comes from

The default game uses **agent logit quantal response equilibrium** (QRE). Both players mix at each decision. A bigger payoff advantage makes an action more likely.

Multiply each hand’s starting weight by how often it bets. Our three hands win against 33.528% of that betting range. Calling wins 20 BB or loses 10 BB, for an advantage of `30 × 0.33528 − 10 = 0.0584 BB`. At 1% of the 20 BB now in the pot, the temperature is 0.2 BB. The logit response gives `1 / (1 + exp(−0.0584 / 0.2)) ≈ 57.25%`.

## Check the math

With Python 3.11 or newer in a virtual environment, run from the checkout.

```sh
python -m pip install ".[test]"
python -m poker_solver --control
```

| Method | How it works |
|---|---|
| [Magnetic mirror descent](../poker_solver/vector.py) | Alternate player updates on a public tree with reach probabilities in log space. |
| [Newton–Krylov](../poker_solver/newton.py) | Trace a branch from near-uniform play using complex-step Jacobian-vector products and restarted GMRES. |
| [Dense Newton](../poker_solver/oracle.py) | Enumerate compatible private deals on a separate tree and build the Jacobian explicitly. |

The three methods agree on every action probability to within `10⁻¹⁰` in this example. The control deliberately skips a step. It uses the opponent’s hand weights without first dividing by their sum at the decision. It solves that equation to a residual of `1.3 × 10⁻¹⁵`, yet one action frequency misses by **25.6 percentage points**.

```sh
python -m native.check                 # Replay Rust policies on enumerated deals
python -m poker_solver --dcfr 1000     # Compare best-response gains
python -m pytest -q                    # Kuhn, Leduc, hold’em and numerical tests
```

## What can still go wrong?

- **The equation matters.** With the same betting frequencies, a chip-maximizing player calls whenever calling is strictly better. The 57.25% response comes from a particular logit model. It makes no prediction about how often a person will call.
- **Residual and distance differ.** A small residual means one more response step would change little. It need not identify a unique solution. [A deliberately ill-conditioned river](../tests/test_rivers.py) has a separate action-distance test.
- **A numerical method can cross branches.** [A synthetic continuation problem](../tests/continuation_cases.py) has a known turning point. In [the tests](../tests/test_newton.py), one trace jumps to a distant root. With the monitor enabled, the trace flags the fold and stalls. This control tests the diagnostic. It provides no evidence of a fold in the poker example.
