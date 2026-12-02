from __future__ import annotations


def card_str_to_idx(card: str) -> int:
    rank_map: dict = {e: i for i, e in enumerate('A 2 3 4 5 6 7 8 9 10 J Q K'.split(' '))}
    suit_map: dict = {e: i for i, e in enumerate('♠♥♦♣')}
    rank: int = rank_map[card[:-1]]
    suit: int = suit_map[card[-1]]
    return rank + (suit * 13)

