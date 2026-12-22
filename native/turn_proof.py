"""Verify exact strategies for examples/turn.json. Standard library only.

Each player has three equally likely hands, and no two of the nine deals
conflict. Values include the starting pot, less future contributions.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

TURN = Path(__file__).with_name("examples") / "turn.json"
BOARD = ("As", "7c", "2d", "Kh")
IP = ("AhQd", "7d7h", "9c8c")
OOP = ("AdJc", "QhQs", "6d4d")
DECK = {r + s for r in "23456789TJQKA" for s in "shdc"}


def five(cards):
    """No straight or flush is possible here. Reject either before using counts."""
    ranks = Counter("23456789TJQKA".index(r) + 2 for r, _ in cards)
    if len({s for _, s in cards}) == 1 or (
        len(ranks) == 5
        and (max(ranks) - min(ranks) == 4 or set(ranks) == {14, 2, 3, 4, 5})
    ):
        raise ValueError("this shortcut cannot rank a straight or flush")
    groups = sorted(((n, r) for r, n in ranks.items()), reverse=True)
    return tuple(zip(*groups))  # compare all multiplicities, then the kickers


def rank(hand, river):
    cards = (*BOARD, hand[:2], hand[2:], river)
    return max(map(five, combinations(cards, 5)))


def deals():
    """OOP's share of a showdown, by private deal and river."""
    result = {}
    for o in OOP:
        for i in IP:
            unseen = DECK.difference(BOARD, (o[:2], o[2:], i[:2], i[2:]))
            if len(unseen) != 44:
                raise ValueError("expected 44 legal rivers for each deal")
            for r in sorted(unseen):
                a, b = rank(o, r), rank(i, r)
                result[o, i, r] = F((a > b) * 2 + (a == b), 2)
    return result


def river_game(values):
    """IP bets or calls the turn with all hands. Any contested river has 20 BB.

    A♥Q♦ and 7♦7♥ always bet or call. 9♣8♣ bets 2/3 when checked to and
    folds to a lead. OOP can lead, check-fold or check-call on each river.
    """
    replies = defaultdict(lambda: [F(0), F(0), F(0)])
    for (o, i, r), share in values.items():
        won = 40 * share - 10  # called 10 BB river bet
        bet = F(2, 3) if i == "9c8c" else F(1)
        checked = (1 - bet) * 20 * share
        row = replies[o, r]
        row[0] += 20 if i == "9c8c" else won
        row[1] += checked
        row[2] += checked + bet * won

    # Maximize AFTER summing compatible IP hands. Each (i, r) has mass
    # 1/(3*44) conditional on o. Subtract the 5 BB OOP already put in.
    entry = {
        o: sum(max(row) for (hand, _), row in replies.items() if hand == o) / (3 * 44)
        - 5
        for o in OOP
    }
    if max(entry.values()) >= 0:
        raise ValueError("the proposed IP strategy fails to force a strict fold")
    # OOP can always check and fold on both streets, guaranteeing zero.
    # Against this IP strategy every alternative to check-fold loses money.
    return F(10), entry


def checkdown_game(values):
    """Upper and lower bounds from two explicit turn policies."""
    equity = defaultdict(F)
    for (o, i, _), share in values.items():
        equity[o, i] += share / 44

    # Fix IP. It calls a lead with AQ and 77. After a check it bets both
    # and bets 98 with probability 19/33. OOP chooses the best line per hand.
    oop_br = F(0)
    for o in OOP:
        lead = fold = call = F(0)
        for i in IP:
            bet = F(19, 33) if i == "9c8c" else F(1)
            called = 20 * equity[o, i] - 5
            checked = (1 - bet) * 10 * equity[o, i]
            lead += 10 if i == "9c8c" else called
            fold += checked
            call += checked + bet * called
        oop_br += max(lead, fold, call) / 9

    # Fix OOP. It always checks, then calls AJ, mixes QQ and folds 64.
    # IP need only choose whether to bet, separately for each holding.
    calls = {"AdJc": F(1), "QhQs": F(14, 33), "6d4d": F(0)}
    ip_br = F(0)
    for i in IP:
        check = bet = F(0)
        for o in OOP:
            share = 1 - equity[o, i]
            check += 10 * share
            bet += calls[o] * (20 * share - 5) + (1 - calls[o]) * 10
        ip_br += max(check, bet) / 9
    if ip_br != 10 - oop_br:
        raise ValueError(f"best replies leave a gap of {ip_br + oop_br - 10}")
    return ip_br


def verify():
    if json.loads(TURN.read_text()) != dict(
        board="".join(BOARD),
        ip=[[h, 1] for h in IP],
        oop=[[h, 1] for h in OOP],
        pot_bb=10,
        stack_bb=45,
        bets=[0.5],
        raises=[],
        max_raises=0,
        all_in=False,
    ):
        raise ValueError("this proof is specific to the supplied turn")
    values = deals()
    full, entry = river_game(values)
    return full, checkdown_game(values), entry


if __name__ == "__main__":
    full, cut, entry = verify()
    print("OOP best net return after putting in 5 BB, allowing river bets")
    for h, v in entry.items():
        print(f"  {h}   {v} BB   ({float(v):.6f})")
    print(f"IP value with river betting   {full} BB")
    print(f"IP value with check-down      {cut} BB")
    print(f"Difference                    {full - cut} BB   ({float(full - cut):.9f})")
