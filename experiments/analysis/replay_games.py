"""Annotated replays for reading by hand: plays seeded rounds with the given models in seats 0-3 and prints every
decision with the model's probabilities, plus its critic's value estimate.

  PLAY: the chosen card with its probability, and the next most likely cards.
  SHOW: each special card the seat could show, with its probability (shown if above 0.5).
  V:    the seat's own critic, converted to points: its estimate of (own score - table average) still to come this round,
        discounted by gamma 0.95 per decision. Positive = it expects to do better than average from here.

Opponents play deterministically (most likely card / threshold 0.5), the same as in --eval.

Usage: python experiments/analysis/replay_games.py --models S0.pt S1.pt S2.pt S3.pt --games 10 [--seed 1] [--out replays.txt]
"""

import argparse

import torch

from game_runner import P, card_name, eval_env, hand_text, model_name, play_round

parser = argparse.ArgumentParser()
parser.add_argument('--models', nargs = 4, required = True, help = 'Checkpoints for seats 0, 1, 2, 3')
parser.add_argument('--games', type = int, default = 10)
parser.add_argument('--seed', type = int, default = 1)
parser.add_argument('--device', default = 'cpu')
parser.add_argument('--threads', type = int, default = 2, help = 'CPU threads for torch')
parser.add_argument('--out', default = None, help = 'Write the replays to this file instead of printing them')
args = parser.parse_args()

m = eval_env(args.device, args.threads)
names = [model_name(path) for path in args.models]

# Each seat's critic, built at the sizes stored in (or inferred from) its checkpoint
critics = []
for path in args.models:
    checkpoint = P.checkpoint_io.load_checkpoint(path, m.device)
    config = P.NetworkConfig.from_checkpoint(checkpoint, 'critic')
    critic = P.CriticNN(config.network_dims, config.state_encoder_dims, config.history_hidden_dim, config.history_num_layers).to(m.device)
    with torch.no_grad():
        critic({k: v.to(m.device) for k, v in m.game_spec.get_dummy_state().items()})
    critic.load_state_dict(checkpoint['critic_state_dict'])
    critics.append(critic.eval())

# The actor's raw logits come from a hook on its last layer stack
captured_logits: list[torch.Tensor] = []
for path in set(args.models):
    actor = m.load_actor_from_checkpoint(path)
    for head in ('SHOW', 'PLAY'):
        actor[head].network.register_forward_hook(lambda module, inputs, output: captured_logits.append(output.detach()))

out_lines: list[str] = []
def emit(line: str = '') -> None:
    if args.out:
        out_lines.append(line)
    else:
        print(line, flush = True)

for game in range(args.games):
    seed = args.seed + game
    trick_state = {'cards_in_trick': 0, 'trick': 0, 'dealt_printed': False}
    emit(f'=== Game {game + 1} (seed {seed}) | ' + ' | '.join(f'seat {s}: {names[s]}' for s in range(4)))

    def on_decision(env, seat, game_state, module_type, actions, inputs, mask):
        logits = captured_logits[-1][0]
        captured_logits.clear()
        with torch.no_grad():
            value = critics[seat](inputs).item() * 100        # reward units are points / 100
        obs = env.raw_state(seat)
        legal = torch.nonzero(mask[0], as_tuple = True)[0].tolist()

        if game_state.startswith('PLAY') and not trick_state['dealt_printed']:
            emit('Hands:')
            for s in range(4):
                emit(f'  seat {s} ({names[s]}): {hand_text(list(env.raw_state(s)["hands"][s][0]))}')
            shown = [(card, mult) for card, mult in obs['stacks'][1]]
            emit('Shown: ' + (', '.join(f'{card_name(c)} x{mult}' for c, mult in shown) if shown else 'nothing'))
            trick_state['dealt_printed'] = True

        if module_type == 'SHOW':
            probs = torch.sigmoid(logits)
            options = ', '.join(f'{card_name(c)} {probs[c].item():.2f}' for c in legal) or 'nothing showable'
            chosen = [card_name(c) for c in torch.nonzero(actions[0], as_tuple = True)[0].tolist()]
            emit(f'{game_state:8s} seat {seat} ({names[seat]}): P(show) {options} -> {"shows " + " ".join(chosen) if chosen else "shows nothing"}'
                 f' | V {value:+.0f}')
            return

        if trick_state['cards_in_trick'] == 0:
            trick_state['trick'] += 1
            emit(f'Trick {trick_state["trick"]} (seat {obs["turnFirstIdx"]} leads)')
        trick_state['cards_in_trick'] = (trick_state['cards_in_trick'] + 1) % 4

        probs = torch.softmax(logits.masked_fill(mask[0] == 0, float('-inf')), dim = -1)
        card = int(torch.argmax(actions[0]).item())
        others = sorted((c for c in legal if c != card), key = lambda c: -probs[c].item())[:3]
        alternatives = ', '.join(f'{card_name(c)} {probs[c].item():.2f}' for c in others)
        emit(f'  seat {seat} ({names[seat]:>14s}): {card_name(card):>3s}  p {probs[card].item():.2f}'
             + (f'  | else {alternatives}' if alternatives else '  | only legal card') + f'  | V {value:+.0f}')

    result = play_round(m, list(args.models), seed, on_decision)
    emit('Round over. Scores: ' + ', '.join(f'seat {s} {result["scores"][s]:+.0f}' for s in range(4)))
    for s in range(4):
        captured = ' '.join(card_name(c) for c in sorted(result['captured'][s]))
        emit(f'  seat {s} ({names[s]}) captured: {captured or "nothing that scores"}')
    emit()

if args.out:
    with open(args.out, 'w') as f:
        f.write('\n'.join(out_lines) + '\n')
    print(f'wrote {args.games} games to {args.out}')
