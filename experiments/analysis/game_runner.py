"""Shared helper for the analysis scripts: plays one round like MultiAgentEnv.play_eval_game (same calls in the same
order, so the same seed gives the same game) and records what each seat was dealt, showed and captured."""

import argparse
import os
import sys
from typing import Any, Callable

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'games', 'gong_zhu'))
import torch          # noqa: E402
import player as P    # noqa: E402

SUITS = '♠♥♦♣'
RANKS = 'A 2 3 4 5 6 7 8 9 10 J Q K'.split()
Q_SPADES, A_HEARTS, J_DIAMONDS, TEN_CLUBS = 11, 13, 36, 48
HEARTS = set(range(13, 26))


def card_name(card: int) -> str:
    return RANKS[card % 13] + SUITS[card // 13]


def hand_text(cards: list[int]) -> str:
    # By suit, low to high with the ace high
    by_suit = {suit: sorted((c for c in cards if c // 13 == suit), key = lambda c: (c % 13 - 1) % 13) for suit in range(4)}
    return '  '.join(SUITS[suit] + ' ' + ' '.join(RANKS[c % 13] for c in by_suit[suit]) for suit in range(4) if by_suit[suit])


def model_name(path: str) -> str:
    name = os.path.basename(path)
    return name.removeprefix('gong_zhu_player_').removesuffix('.pt')


def eval_env(device: str = 'cpu', threads: int = 2) -> Any:
    # Few CPU threads by default, so analysis can run next to a training run without slowing it much
    torch.set_num_threads(threads)
    return P.MultiAgentEnv(args = argparse.Namespace(device = device, model_dir = '.'), mode = P.MultiAgentEnv.ModelModes.eval)


def play_round(m: Any, seat_paths: list[str], seed: int, on_decision: Callable[..., None] | None = None,
               override: Callable[..., torch.Tensor] | None = None) -> dict[str, Any]:
    # on_decision(env, seat, game_state, module_type, actions, inputs, mask) is called before each move is applied
    # override(env, seat, game_state, module_type, actions, mask) may return different actions to apply instead
    m.num_envs = 1
    m.reset()
    m._turn_order = [str(seat) for seat in range(m.num_agents)]
    m.load_models(seat_paths)

    env = P.gong_zhu.Env(P.GAME_SETTINGS['SETTINGS'])
    for seat in range(m.num_agents):
        m.reset_game_state(seat)

    env.reset(seed)
    for seat in range(m.num_agents):
        m.get_observation(env, 0, seat)

    m.apply_command(env, 0, 0, 'DEAL')
    for seat in range(m.num_agents):
        m.get_observation(env, 0, seat)

    dealt: list[list[int]] | None = None
    shown: dict[int, tuple[int, int]] = {}         # card -> (seat that showed it, multiplier)
    while True:
        game_state = env.game_state()
        if game_state in {'SCORE', 'LEADERBOARD'}:
            break

        seat = env.current_seat()
        if seat < 0:
            break

        if dealt is None and game_state.startswith('PLAY'):
            states = [env.raw_state(s) for s in range(m.num_agents)]
            dealt = [list(states[s]['hands'][s][0]) for s in range(m.num_agents)]
            multipliers = {card: multiplier for card, multiplier in states[0]['stacks'][1]}
            shown = {card: (s, multipliers[card]) for s in range(m.num_agents) for card in states[0]['hands'][s][1]}

        module_type = m.game_spec.get_actor_module_type(game_state)
        if module_type == '':
            break

        with torch.no_grad():
            actions, log_probs, inputs, mask = m.get_action(seat, module_type, actor = m.eval_actors[seat])

        if on_decision is not None:
            on_decision(env, seat, game_state, module_type, actions, inputs, mask)
        if override is not None:
            actions = override(env, seat, game_state, module_type, actions, mask)

        for command in m.game_spec.action_to_commands(actions[0], m._player_views[seat].ensure_latest_observation(), seat):
            m.apply_command(env, 0, seat, command)

        for observed_seat in range(m.num_agents):
            m.get_observation(env, 0, observed_seat)

    end = env.raw_state(0)
    return {
        'dealt': dealt,
        'shown': shown,
        'captured': [list(end['hands'][s][2]) for s in range(m.num_agents)],
        'scores': [float(score[1]) for score in end['scores']],
    }
