"""Scenario checks mined from real games: plays seeded duplicate sets and, at every PLAY decision that matches a
scenario, records whether the model made the clearly right move and the probability it gave that move.

  pig dump, void:      holds Q♠, can't follow the led suit (not spades)            -> discard Q♠
  pig dump, covered:   spades led, A♠ or K♠ already winning the trick, holds Q♠  -> play Q♠ (someone else takes it)
  A♥ dump, void:       holds A♥ but not Q♠, can't follow the led suit (not hearts) -> discard A♥
  guard dump, covered: spades led, A♠ already on the trick, holds K♠ (and no Q♠) -> play K♠ (it can't win now)

In each, the right move gives a dangerous card away with no risk of winning the trick, so it's right in nearly every
position (the rare exception is a seat going for all the hearts). Decisions where that card isn't a legal move are
skipped. CPU is fine.

Usage: python experiments/analysis/scenarios.py --models A.pt B.pt C.pt D.pt --sets 300 [--out results.txt]
"""

import argparse
import collections
import random
import time

import torch

from game_runner import A_HEARTS, HEARTS, J_DIAMONDS, Q_SPADES, TEN_CLUBS, card_name, eval_env, model_name, play_round

A_SPADES, K_SPADES = 0, 12

parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs = 4, required = True)
parser.add_argument('--sets', type = int, default = 300)
parser.add_argument('--seed', type = int, default = 1)
parser.add_argument('--device', default = 'cpu')
parser.add_argument('--threads', type = int, default = 2, help = 'CPU threads for torch')
parser.add_argument('--out', default = None, help = 'Also append the report to this file')
args = parser.parse_args()

m = eval_env(args.device, args.threads)

# The PLAY head's logits come from a hook on its last layer stack
captured_logits: list[torch.Tensor] = []
for path in set(args.models):
    m.load_actor_from_checkpoint(path)['PLAY'].network.register_forward_hook(
        lambda module, inputs, output: captured_logits.append(output.detach()))


def card_kind(card: int) -> str:
    if card in (Q_SPADES, A_HEARTS, J_DIAMONDS, TEN_CLUBS):
        return card_name(card)
    if card in HEARTS:
        return 'other ♥'
    if card // 13 == 0 and strength(card) >= strength(12):
        return 'K♠/A♠'
    return 'other'


def strength(card: int) -> int:
    return (card % 13 - 1) % 13     # 2 lowest ... A highest


def scenario_of(obs: dict, seat: int) -> tuple[str, int] | None:
    hands = obs['hands']
    lead_seat = obs['turnFirstIdx']
    if lead_seat == seat or not hands[lead_seat][3]:
        return None
    led_suit = hands[lead_seat][3][0] // 13
    hand = set(hands[seat][0])
    on_trick = [hands[s][3][0] for s in range(4) if hands[s][3]]
    winning = max((c for c in on_trick if c // 13 == led_suit), key = strength)
    void = not any(c // 13 == led_suit for c in hand)

    if Q_SPADES in hand and void and led_suit != 0:
        return 'pig dump, void', Q_SPADES
    if Q_SPADES in hand and led_suit == 0 and winning in (A_SPADES, K_SPADES):
        return 'pig dump, covered', Q_SPADES
    if A_HEARTS in hand and Q_SPADES not in hand and void and led_suit != 1:
        return 'A♥ dump, void', A_HEARTS
    if K_SPADES in hand and Q_SPADES not in hand and led_suit == 0 and A_SPADES in on_trick:
        return 'guard dump, covered', K_SPADES
    return None


stats: dict[tuple, list[tuple[bool, float]]] = collections.defaultdict(list)    # (model, scenario) -> [(right, prob)]
# Pig dump when void, when the model didn't dump it: what it played instead, and whether it took Q♠ itself later
missed_pig: dict[str, list[tuple[str, bool]]] = collections.defaultdict(list)
start = time.time()
rng = random.Random(args.seed)
for set_idx in range(args.sets):
    deal_seed = rng.getrandbits(32)
    for rotation in range(4):
        seat_paths = [args.models[(i + rotation) % 4] for i in range(4)]
        missed_this_round: list[tuple[int, str]] = []

        def on_decision(env, seat, game_state, module_type, actions, inputs, mask, seat_paths = seat_paths,
                        missed_this_round = missed_this_round):
            if module_type != 'PLAY':
                captured_logits.clear()
                return
            logits = captured_logits[-1][0]
            captured_logits.clear()
            found = scenario_of(env.raw_state(seat), seat)
            if found is None:
                return
            scenario, right_card = found
            if not mask[0][right_card]:
                return      # e.g. a shown card can't be played the first time its suit is led
            probs = torch.softmax(logits.masked_fill(mask[0] == 0, float('-inf')), dim = -1)
            chosen = int(torch.argmax(actions[0]).item())
            stats[(model_name(seat_paths[seat]), scenario)].append((chosen == right_card, probs[right_card].item()))
            if scenario == 'pig dump, void' and chosen != right_card:
                missed_this_round.append((seat, card_kind(chosen)))

        result = play_round(m, seat_paths, deal_seed, on_decision)
        for seat, kind in missed_this_round:
            missed_pig[model_name(seat_paths[seat])].append((kind, Q_SPADES in result['captured'][seat]))
    if (set_idx + 1) % 25 == 0:
        print(f'  {set_idx + 1} / {args.sets} sets ({time.time() - start:.0f}s)', flush = True)

scenarios = ['pig dump, void', 'pig dump, covered', 'A♥ dump, void', 'guard dump, covered']
lines = [f'=== scenarios | {args.sets} sets x 4 rotations | seed {args.seed} | models: {", ".join(model_name(p) for p in args.models)}',
         f'{"model":>16s} | ' + ' | '.join(f'{s:^27s}' for s in scenarios),
         f'{"":>16s} | ' + ' | '.join(f'{"n":>5s} {"right":>7s} {"mean p(right)":>13s}' for _ in scenarios)]
for name in sorted({k[0] for k in stats}):
    cells = []
    for scenario in scenarios:
        rows = stats.get((name, scenario), [])
        if rows:
            cells.append(f'{len(rows):5d} {100 * sum(r for r, _ in rows) / len(rows):6.1f}% {sum(p for _, p in rows) / len(rows):13.3f}')
        else:
            cells.append(f'{0:5d} {"-":>7s} {"-":>13s}')
    lines.append(f'{name:>16s} | ' + ' | '.join(cells))
lines.append('')
lines.append('pig dump, void, when it played something else instead: what it played, and how often it took Q♠ itself later that round')
for name in sorted(missed_pig):
    rows = missed_pig[name]
    kinds = collections.Counter(kind for kind, _ in rows)
    lines.append(f'{name:>16s}: n {len(rows):4d} | took Q♠ later {100 * sum(t for _, t in rows) / len(rows):5.1f}% | played '
                 + ', '.join(f'{kind} {100 * count / len(rows):.0f}%' for kind, count in kinds.most_common()))
lines.append(f'(right: share of matching decisions where the model played {card_name(Q_SPADES)} / {card_name(Q_SPADES)} / '
             f'{card_name(A_HEARTS)} / {card_name(K_SPADES)}; mean p(right): the probability it gave that card) | {time.time() - start:.0f}s')

report = '\n'.join(lines)
print(report)
if args.out:
    with open(args.out, 'a') as f:
        print(report, file = f)
