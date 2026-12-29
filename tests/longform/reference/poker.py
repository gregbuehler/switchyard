"""Last Train Draw

Run python3 poker.py to start. You have 27 play credits. Type deal to stake
two credits. Enter hold 1 4 to keep the first and fourth cards, hold to
replace all five or hold 1 2 3 4 5 to stand pat. Type quit to leave.

CHECK A straight 33
CHECK B full_house 42
CHECK C straight_flush 74
"""

import random
from collections import Counter

RANKS = "23456789TJQKA"
DECK = [rank + suit for suit in "CDHS" for rank in RANKS]
AWARDS = {
    "straight_flush": 49,
    "quads": 24,
    "full_house": 17,
    "flush": 11,
    "straight": 8,
    "trips": 6,
    "two_pair": 4,
    "pair": 2,
    "high": 0,
}


def score(hand):
    ranks = sorted(RANKS.index(card[0]) for card in hand)
    counts = sorted(Counter(ranks).values(), reverse=True)
    flush = len({card[1] for card in hand}) == 1
    straight = ranks == [0, 1, 2, 3, 12] or (len(counts) == 5 and ranks[-1] - ranks[0] == 4)
    if straight:
        return "straight_flush" if flush else "straight"
    if flush:
        return "flush"
    return {
        (4, 1): "quads",
        (3, 2): "full_house",
        (3, 1, 1): "trips",
        (2, 2, 1): "two_pair",
        (2, 1, 1, 1): "pair",
    }.get(tuple(counts), "high")


def game():
    print(__doc__.partition("CHECK")[0])
    credits, cards = 27, None
    while credits >= 2 or cards is not None:
        print(f"{credits} credits •", "deal or quit" if cards is None else "hold positions or quit")
        try:
            command = input().split()
        except EOFError:
            return
        if command == ["quit"]:
            return
        args = command[1:]
        if cards is None and command[:1] == ["deal"]:
            offered = args or random.sample(DECK, 10)
            if len(offered) == len(set(offered)) == 10 and all(c in DECK for c in offered):
                cards = offered
                credits -= 2
                print(" ".join(f"{i}:{card}" for i, card in enumerate(cards[:5], 1)))
                continue
        elif (
            cards is not None
            and command[:1] == ["hold"]
            and len(set(args)) == len(args)
            and set(args) <= set("12345")
        ):
            draws = iter(cards[5:])
            final = [card if str(i) in args else next(draws) for i, card in enumerate(cards[:5], 1)]
            rank = score(final)
            credits += AWARDS[rank]
            print("Final", *final)
            print("RESULT", rank, credits)
            cards = None
            continue
        print("ERROR")
    print("Out of credits. Thanks for playing!")


if __name__ == "__main__":
    game()
