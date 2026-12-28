# A turn game with an exact answer

In this game, the player in position (IP) can secure the entire 10 BB pot on the turn. Take away river betting and IP’s game value falls to about 8.84 BB. Here’s how to verify both values.

On A♠7♣2♦K♥, each player has 45 BB behind. The only bet size is half the pot, with no raises, shoves or rake. The [two ranges](../native/examples/turn.json) give nine equally likely deals and 44 possible rivers per deal. Count the original pot as winnings and subtract only chips committed from here on. The two payoffs sum to 10 BB.

[Run the proof](../native/turn_proof.py) with `python native/turn_proof.py`. It uses integer counts and rational arithmetic. It ranks all 21 five-card subsets, first rejecting straights and flushes, which never occur in these deals. It imports no solver code.

## With river betting

IP bets 5 BB after a turn check and calls any lead. If the hand continues, the pot is 20 BB. IP bets 10 BB or calls a lead with A♥Q♦ and 7♦7♥. With 9♣8♣, IP bets with probability 2/3 after a check and folds to a lead.

**Why two thirds?** Take A♦J♣ on a T♠ river. All three holdings are still possible. Only 9♣8♣ loses to ace-jack. Its share of bets is `(2/3) / (1 + 1 + 2/3) = 1/4`. Calling wins 30 BB or loses 10 BB from the river decision. A♦J♣ is indifferent. On some rivers the answer changes.

For each hand the out-of-position player (OOP) holds and each possible river, consider leading, check-folding and check-calling. If IP checks back, award the showdown share. **Sum over compatible IP hands before choosing a response.** Picking the best action separately for every deal would let OOP see the opponent’s cards. Sum the best returns over river cards, divide by `3 × 44` and subtract the turn contribution.

| OOP | Best net return after committing 5 BB | Check and fold on the turn |
|---|---:|---:|
| A♦J♣ | −65/99 BB | 0 |
| Q♥Q♠ | −155/99 BB | 0 |
| 6♦4♦ | −145/33 BB | 0 |

This covers both ways OOP can put chips in. IP always calls a lead, and always bets when checked to. The same three hands arrive on the river either way.

IP therefore guarantees at least 10 BB. OOP can always check and fold to every bet on both streets, giving up no additional chips. That caps IP at 10 BB. The strategies attain the same bound. They form an equilibrium, and every deal ends on the turn.

## With a forced river check-down

The same 396 showdowns give the following OOP equity counts out of 44, with ties split.

| OOP holding | vs A♥Q♦ | vs 7♦7♥ | vs 9♣8♣ |
|---|---:|---:|---:|
| A♦J♣ | 6 | 0 | 44 |
| Q♥Q♠ | 1 | 2 | 44 |
| 6♦4♦ | 0 | 0 | 6 |

Try the following pair of strategies.

- **IP** calls a lead with ace-queen and sevens, folding nine-eight. After a check, IP bets the first two hands and bets nine-eight with probability **19/33**.
- **OOP** checks every hand. Facing a bet, OOP always calls with ace-jack, calls **14/33** of the time with queens, and folds six-four.

Here’s where the fractions come from. With queens, calling versus the first two hands earns `20 × 1/44 − 5` and `20 × 2/44 − 5`. Against nine-eight it earns 15. To make queens indifferent, `−10 + 60/44 + 15p = 0`, giving the bet probability `p = 19/33`.

Nine-eight wins only against six-four after checking. Summing over the three equally weighted hands, the check earns `10 × 38/44` before dividing by three. Betting earns `−5 + (10 − 15q) + 10` on the same basis, where `q` is the call rate with queens. Equating the two gives `q = 14/33`.

**Check every deviation.** The script maximizes OOP’s payoff separately for each holding over lead, check-fold and check-call. Then it maximizes IP’s payoff against OOP’s fixed strategy. Both bounds on IP’s value are **28,885 / 3,267 BB**. The option to bet the river adds **3,785 / 3,267 BB**, approximately 1.158555.

## What that leaves open

The fractions certify the values of these two games. The [comparison script](../native/compare.py) asks how much a player loses by taking a turn strategy learned in one game into the other. The answer depends on the actual frequencies the solver returns, even at decisions that the opponent rarely reaches.

The [independent replay](../native/check_streets.py) checks that the two unrestricted intervals contain their exact values and that the selected turn probabilities stay fixed after river betting returns. The two locked games have numerical bounds only. Adding a hand, a raise or a different bet size changes the problem.
