"""Where do each model's points come from? Plays duplicate-deal sets the way player.py --eval does (one seeded deal,
all 4 seat rotations) and reports per model: round score, how often it captures each scoring card (Q♠ -100, J♦ +100,
10♣ doubles, hearts), how often it takes all 13 hearts, and how often it shows each special card it was dealt --
split by whether it was dealt that card. CPU is fine.

Usage: python experiments/analysis/point_sources.py --models A.pt B.pt C.pt D.pt [more] --sets 200 [--out results.txt]
With more than 4 models, each set uses a random 4. Names in the output are the file names without gong_zhu_player_ / .pt.
"""

import argparse
import collections
import math
import random
import time

from game_runner import A_HEARTS, HEARTS, J_DIAMONDS, Q_SPADES, TEN_CLUBS, card_name, eval_env, model_name, play_round

parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs = '+', required = True)
parser.add_argument('--sets', type = int, default = 200)
parser.add_argument('--seed', type = int, default = 1)
parser.add_argument('--device', default = 'cpu')
parser.add_argument('--threads', type = int, default = 2, help = 'CPU threads for torch')
parser.add_argument('--out', default = None, help = 'Also append the report to this file')
args = parser.parse_args()

m = eval_env(args.device, args.threads)
rng = random.Random(args.seed)
rows: list[dict] = []                               # one per model per round
start = time.time()
for set_idx in range(args.sets):
    set_models = list(args.models) if len(args.models) == 4 else rng.sample(args.models, 4)
    deal_seed = rng.getrandbits(32)
    for rotation in range(4):
        seat_paths = [set_models[(i + rotation) % 4] for i in range(4)]
        result = play_round(m, seat_paths, deal_seed)
        for seat, path in enumerate(seat_paths):
            rows.append({
                'model': model_name(path),
                'score': result['scores'][seat],
                'dealt_own': set(result['dealt'][seat]),
                'captured': set(result['captured'][seat]),
                'shown': {card for card, (owner, _) in result['shown'].items() if owner == seat},
            })
    if (set_idx + 1) % 25 == 0:
        print(f'  {set_idx + 1} / {args.sets} sets ({time.time() - start:.0f}s)', flush = True)

def rate(selected: list[dict], test) -> str:
    if not selected:
        return '   -  '
    p = sum(1 for r in selected if test(r)) / len(selected)
    return f'{100 * p:5.1f}%'

lines = [f'=== point sources | {args.sets} sets x 4 rotations | seed {args.seed} | models: {", ".join(model_name(p) for p in args.models)}']
by_model = collections.defaultdict(list)
for r in rows:
    by_model[r['model']].append(r)

lines.append(f'{"model":>16s} {"rounds":>6s} {"mean score":>13s} | {"takes Q♠":>8s} {"if dealt":>8s} {"if not":>7s} | '
             f'{"takes J♦":>8s} {"if dealt":>8s} | {"takes 10♣":>9s} | {"hearts":>6s} {"moon":>6s} | '
             f'{"shows Q♠":>8s} {"shows A♥":>8s} {"shows J♦":>8s} {"shows 10♣":>9s} (each: when dealt it)')
for name, rs in sorted(by_model.items()):
    scores = [r['score'] for r in rs]
    mean = sum(scores) / len(scores)
    sd = math.sqrt(sum((s - mean) ** 2 for s in scores) / max(1, len(scores) - 1))
    dealt = lambda card: [r for r in rs if card in r['dealt_own']]
    not_dealt = lambda card: [r for r in rs if card not in r['dealt_own']]
    hearts = sum(len(r['captured'] & HEARTS) for r in rs) / len(rs)
    lines.append(
        f'{name:>16s} {len(rs):6d} {mean:+7.1f} ± {1.96 * sd / math.sqrt(len(rs)):4.1f} | '
        f'{rate(rs, lambda r: Q_SPADES in r["captured"]):>8s} {rate(dealt(Q_SPADES), lambda r: Q_SPADES in r["captured"]):>8s} '
        f'{rate(not_dealt(Q_SPADES), lambda r: Q_SPADES in r["captured"]):>7s} | '
        f'{rate(rs, lambda r: J_DIAMONDS in r["captured"]):>8s} {rate(dealt(J_DIAMONDS), lambda r: J_DIAMONDS in r["captured"]):>8s} | '
        f'{rate(rs, lambda r: TEN_CLUBS in r["captured"]):>9s} | {hearts:6.2f} {rate(rs, lambda r: HEARTS <= r["captured"]):>6s} | '
        + ' '.join(f'{rate(dealt(card), lambda r, card = card: card in r["shown"]):>8s}' for card in (Q_SPADES, A_HEARTS, J_DIAMONDS, TEN_CLUBS)))

lines.append('(takes X: share of rounds the model captured X; "if dealt" / "if not": the same, split by whether X was in its own '
             'dealt hand; hearts: mean hearts captured per round; moon: captured all 13 hearts)')
lines.append(f'cards: {card_name(Q_SPADES)} {card_name(A_HEARTS)} {card_name(J_DIAMONDS)} {card_name(TEN_CLUBS)} | {time.time() - start:.0f}s')

report = '\n'.join(lines)
print(report)
if args.out:
    with open(args.out, 'a') as f:
        print(report, file = f)
