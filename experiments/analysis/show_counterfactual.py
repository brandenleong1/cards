"""Does showing a special card pay? For every round where a seat is dealt Q♠ / A♥ / J♦ / 10♣, replays the same deal
with only that seat's show decision for that card flipped, and compares the seat's own round score:

  it showed the card   -> replay where it never shows it
  it didn't show it    -> replay where it shows it at its first chance

Everything else (deal, other seats, the rest of its own play) is the models' normal deterministic play, so the
difference is the full effect of that one decision. Two deltas, actual - flipped, both positive when the model's own
choice was the better one:
  own:      the seat's own score
  relative: its score minus the mean of the other three (what training rewards and what the eval ratings compare)
A negative mean for "showed" means it shows that card too often (and vice versa).
CPU is fine.

Usage: python experiments/analysis/show_counterfactual.py --models A.pt B.pt C.pt D.pt --sets 300 [--out results.txt]
"""

import argparse
import collections
import math
import random
import time

from game_runner import A_HEARTS, J_DIAMONDS, Q_SPADES, TEN_CLUBS, card_name, eval_env, model_name, play_round

SPECIALS = (Q_SPADES, A_HEARTS, J_DIAMONDS, TEN_CLUBS)

parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs = 4, required = True)
parser.add_argument('--sets', type = int, default = 300)
parser.add_argument('--seed', type = int, default = 1)
parser.add_argument('--device', default = 'cpu')
parser.add_argument('--threads', type = int, default = 2, help = 'CPU threads for torch')
parser.add_argument('--out', default = None, help = 'Also append the report to this file')
args = parser.parse_args()


def flip_show(flip_seat: int, card: int, showed: bool):
    first_chance = [True]

    def override(env, seat, game_state, module_type, actions, mask):
        if seat != flip_seat or module_type != 'SHOW' or not mask[0][card]:
            return actions
        actions = actions.clone()
        if showed:
            actions[0][card] = 0
        elif first_chance[0]:
            actions[0][card] = 1
            first_chance[0] = False
        return actions

    return override


def relative(scores: list[float], seat: int) -> float:
    return scores[seat] - sum(s for i, s in enumerate(scores) if i != seat) / 3


m = eval_env(args.device, args.threads)
rng = random.Random(args.seed)
deltas: dict[tuple, list[float]] = collections.defaultdict(list)     # (model, card, choice) -> [own delta]
rel_deltas: dict[tuple, list[float]] = collections.defaultdict(list)  # (model, card, choice) -> [relative delta]
actual_scores: dict[tuple, list[float]] = collections.defaultdict(list)
start = time.time()
replays = 0
for set_idx in range(args.sets):
    deal_seed = rng.getrandbits(32)
    for rotation in range(4):
        seat_paths = [args.models[(i + rotation) % 4] for i in range(4)]
        base = play_round(m, seat_paths, deal_seed)
        for seat, path in enumerate(seat_paths):
            for card in SPECIALS:
                if card not in base['dealt'][seat]:
                    continue
                owner, multiplier = base['shown'].get(card, (None, None))
                showed = owner == seat
                choice = f'showed x{multiplier}' if showed else 'not shown'
                flipped = play_round(m, seat_paths, deal_seed, override = flip_show(seat, card, showed))
                replays += 1
                key = (model_name(path), card_name(card), choice)
                deltas[key].append(base['scores'][seat] - flipped['scores'][seat])
                rel_deltas[key].append(relative(base['scores'], seat) - relative(flipped['scores'], seat))
                actual_scores[key].append(base['scores'][seat])
    if (set_idx + 1) % 25 == 0:
        print(f'  {set_idx + 1} / {args.sets} sets, {replays} flipped replays ({time.time() - start:.0f}s)', flush = True)


def mean_ci(values: list[float]) -> str:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else float('nan')
    return f'{mean:+7.1f} ± {1.96 * sd / math.sqrt(n):5.1f}'


lines = [f'=== show counterfactual | {args.sets} sets x 4 rotations | seed {args.seed} | {replays} flipped replays | '
         f'models: {", ".join(model_name(p) for p in args.models)}',
         f'{"model":>16s} {"card":>4s} {"actual choice":>13s} {"rounds":>6s} | {"actual score":>15s} | {"own delta":>15s} | {"relative delta":>15s}']
for key in sorted(deltas, key = lambda k: (k[0], SPECIALS.index(next(c for c in SPECIALS if card_name(c) == k[1])), k[2])):
    name, card, choice = key
    lines.append(f'{name:>16s} {card:>4s} {choice:>13s} {len(deltas[key]):6d} | {mean_ci(actual_scores[key]):>15s} | '
                 f'{mean_ci(deltas[key]):>15s} | {mean_ci(rel_deltas[key]):>15s}')
lines.append('(delta > 0: the model\'s own show decision did better than the flipped one; relative = own score minus the other '
             'three\'s mean. Flipped = never show it if it showed, show it at the first chance if it didn\'t; the rest of the round '
             'is played normally)')
lines.append(f'{time.time() - start:.0f}s')

report = '\n'.join(lines)
print(report)
if args.out:
    with open(args.out, 'a') as f:
        print(report, file = f)
