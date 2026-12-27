"""Are missed free dumps really mistakes? Plays seeded duplicate sets, finds the "pig dump, void" and "A♥ dump, void"
decisions from scenarios.py, and replays each round with only that one decision changed:

  missed (played something else) -> replay where it dumps the card (Q♠ / A♥) at that decision
  dumped                         -> replay where it plays its most likely other card instead (a control)

The rest of the round is the models' normal deterministic play. delta = actual - replay, in relative score (own score
minus the mean of the other three, what training and the eval reward) and in own score. For "missed", a negative mean
says dumping would have been better, so the misses are mistakes; for "dumped" a positive mean says dumping was right.
CPU is fine.

Usage: python experiments/analysis/dump_counterfactual.py --models A.pt B.pt C.pt D.pt --sets 300 [--out results.txt]
"""

import argparse
import collections
import math
import random
import time

import torch

from game_runner import eval_env, model_name, play_round, scenario_of

SCENARIOS = ('pig dump, void', 'A♥ dump, void')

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


def relative(scores: list[float], seat: int) -> float:
    return scores[seat] - sum(s for i, s in enumerate(scores) if i != seat) / 3


def force_card(force_seat: int, force_play_idx: int, card: int):
    # Plays [card] at [force_seat]'s [force_play_idx]-th PLAY decision of the round (counting from 0)
    play_counts = collections.Counter()

    def override(env, seat, game_state, module_type, actions, mask):
        if module_type != 'PLAY':
            return actions
        play_idx = play_counts[seat]
        play_counts[seat] += 1
        if seat != force_seat or play_idx != force_play_idx:
            return actions
        assert mask[0][card], 'forced card must be legal'
        forced = torch.zeros_like(actions)
        forced[0][card] = 1
        return forced

    return override


rel_deltas: dict[tuple, list[float]] = collections.defaultdict(list)    # (model, scenario, case) -> [relative delta]
own_deltas: dict[tuple, list[float]] = collections.defaultdict(list)
rng = random.Random(args.seed)
start = time.time()
replays = 0
for set_idx in range(args.sets):
    deal_seed = rng.getrandbits(32)
    for rotation in range(4):
        seat_paths = [args.models[(i + rotation) % 4] for i in range(4)]
        found: list[tuple[int, int, str, str, int]] = []     # (seat, play_idx, scenario, case, card to force)
        play_counts = collections.Counter()

        def on_decision(env, seat, game_state, module_type, actions, inputs, mask, found = found, play_counts = play_counts):
            if module_type != 'PLAY':
                captured_logits.clear()
                return
            logits = captured_logits[-1][0]
            captured_logits.clear()
            play_idx = play_counts[seat]
            play_counts[seat] += 1
            match = scenario_of(env.raw_state(seat), seat)
            if match is None or match[0] not in SCENARIOS or not mask[0][match[1]]:
                return
            scenario, right_card = match
            chosen = int(torch.argmax(actions[0]).item())
            if chosen != right_card:
                found.append((seat, play_idx, scenario, 'missed', right_card))
            else:
                others = logits.masked_fill(mask[0] == 0, float('-inf'))
                others[right_card] = float('-inf')
                if torch.isfinite(others).any():
                    found.append((seat, play_idx, scenario, 'dumped', int(torch.argmax(others).item())))

        base = play_round(m, seat_paths, deal_seed, on_decision)
        for seat, play_idx, scenario, case, card in found:
            replay = play_round(m, seat_paths, deal_seed, override = force_card(seat, play_idx, card))
            replays += 1
            key = (model_name(seat_paths[seat]), scenario, case)
            rel_deltas[key].append(relative(base['scores'], seat) - relative(replay['scores'], seat))
            own_deltas[key].append(base['scores'][seat] - replay['scores'][seat])
    if (set_idx + 1) % 25 == 0:
        print(f'  {set_idx + 1} / {args.sets} sets, {replays} replays ({time.time() - start:.0f}s)', flush = True)


def mean_ci(values: list[float]) -> str:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else float('nan')
    return f'{mean:+7.1f} ± {1.96 * sd / math.sqrt(n):5.1f}'


lines = [f'=== dump counterfactual | {args.sets} sets x 4 rotations | seed {args.seed} | {replays} replays | '
         f'models: {", ".join(model_name(p) for p in args.models)}',
         f'{"model":>16s} {"scenario":>15s} {"case":>7s} {"n":>5s} | {"relative delta":>15s} | {"own delta":>15s}']
for key in sorted(rel_deltas):
    name, scenario, case = key
    lines.append(f'{name:>16s} {scenario:>15s} {case:>7s} {len(rel_deltas[key]):5d} | {mean_ci(rel_deltas[key]):>15s} | '
                 f'{mean_ci(own_deltas[key]):>15s}')
lines.append('(delta = actual - replay. missed: replay dumps the card, so delta < 0 means the miss was a mistake. dumped: replay '
             f'plays its next most likely card, so delta > 0 means dumping was right) | {time.time() - start:.0f}s')

report = '\n'.join(lines)
print(report)
if args.out:
    with open(args.out, 'a') as f:
        print(report, file = f)
