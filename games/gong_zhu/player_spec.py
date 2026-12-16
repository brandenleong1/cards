from __future__ import annotations

import dataclasses
import enum
import itertools as it
import math
import re

import numpy as np
import torch

from typing import Any

from cards.rl.encoding import rotate_seats
from cards.rl.game_spec import GameSpec, PlayerView
from cards.deck import card_str_to_idx


GAME_SETTINGS: dict[str, Any]   = {}
GAME_SETTINGS['NUM_PLAYERS']    = 4
GAME_SETTINGS['NUM_CARDS']      = 52 * 1
GAME_SETTINGS['SETTINGS']       = {'expose3': True, 'zhu_yang_man_juan': True, 'num_players': GAME_SETTINGS['NUM_PLAYERS']}

SERIALIZE_STATE_ORDER = {
    'state': ('game_state', 'hand', 'scores', 'current_trick', 'collected_cards', 'exposed'),
    'history': ('play_history', 'leader_history')
}

@dataclasses.dataclass(frozen = True)
class NetworkConfig:
    network_dims:           tuple[int, ...]     # followed by the output layer
    state_encoder_dims:     tuple[int, ...]
    history_hidden_dim:     int
    history_num_layers:     int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    # network: 'actor' or 'critic'. Checkpoints saved before sizes were stored get them from their weight shapes
    @staticmethod
    def from_checkpoint(checkpoint: dict[str, Any], network: str) -> NetworkConfig:
        if f'{network}_config' in checkpoint:
            return NetworkConfig(**checkpoint[f'{network}_config'])
        return NetworkConfig.from_state_dict(checkpoint[f'{network}_state_dict'], prefix = 'PLAY.' if network == 'actor' else '')

    @staticmethod
    def from_state_dict(state_dict: dict[str, torch.Tensor], prefix: str) -> NetworkConfig:
        def linear_out_dims(module: str) -> list[int]:
            weights = {int(key.split('.')[-2]): value for key, value in state_dict.items()
                       if key.startswith(f'{prefix}{module}.') and key.endswith('.weight') and value.dim() == 2}
            return [weights[index].shape[0] for index in sorted(weights)]

        gru_layers = [value for key, value in state_dict.items() if key.startswith(f'{prefix}history_encoder.gru.weight_hh_l')]
        return NetworkConfig(
            network_dims =          tuple(linear_out_dims('network')[:-1]),     # the last linear layer is the output
            state_encoder_dims =    tuple(linear_out_dims('state_encoder')),
            history_hidden_dim =    gru_layers[0].shape[1],
            history_num_layers =    len(gru_layers)
        )

ACTOR_CONFIG = NetworkConfig(
    network_dims =          (2048, 1024, 512, 256),
    state_encoder_dims =    (2048, 1024, 512),
    history_hidden_dim =    512,
    history_num_layers =    2
)

CRITIC_CONFIG = NetworkConfig(
    network_dims =          (2048, 1024, 512, 256, 128),
    state_encoder_dims =    (1024, 512, 256),
    history_hidden_dim =    256,
    history_num_layers =    2
)

PLAYED_CARD_PATTERN = re.compile('Player \\[(.*)\\] played card \\[(.*)\\]')


class GameStates(enum.Enum):
    SHOW_3 =        0
    SHOW_ALL =      1
    PLAY_0 =        2
    PLAY_1 =        3
    PLAY_2 =        4
    PLAY_3 =        5
    SCORE =         6
    LEADERBOARD =   7


def update_environment_settings(msg: dict) -> None:
    GAME_SETTINGS['NUM_CARDS'] =    52 * msg['data']['gameData']['numDecks']
    if len(msg['data']['gameData']['turnOrder']):
        GAME_SETTINGS['NUM_PLAYERS'] =  len(msg['data']['gameData']['turnOrder'])

class GongZhuSpec(GameSpec):
    def __init__(self) -> None:
        super().__init__(
            name = 'gong_zhu',
            num_players = GAME_SETTINGS['NUM_PLAYERS'],
            action_dim = GAME_SETTINGS['NUM_CARDS'],
            actor_heads = ('SHOW', 'PLAY')
        )

    def new_player_view(self, player_id: int) -> GongZhuView:
        return GongZhuView(self, player_id)

    @staticmethod
    def serialize_state(states: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        num_players = GAME_SETTINGS['NUM_PLAYERS']
        num_cards = GAME_SETTINGS['NUM_CARDS']
        num_tricks = math.ceil(num_cards / num_players)

        play_history = states['play_history'].reshape(-1, num_tricks, num_players, num_cards)
        leader_history = states['leader_history'].reshape(-1, num_tricks, num_players)

        cards_played_per_player = play_history.sum(dim = 1).flatten(start_dim = 1)          # (B, P * C)
        cards_remaining = 1 - play_history.sum(dim = (1, 2)).clamp(0, 1)                    # (B, C)
        tricks_won = leader_history.sum(dim = 1)                                            # (B, P)
        trick_number = leader_history.any(dim = -1).sum(dim = -1, keepdim = True).float()   # (B, 1)

        state_parts = [states[k].flatten(start_dim = 1) for k in SERIALIZE_STATE_ORDER['state']]
        state_parts.extend([cards_played_per_player, cards_remaining, tricks_won, trick_number])
        state = torch.concatenate(state_parts, dim = -1)

        return state, play_history, leader_history

    def encode_observation(self, observation: dict, turn_idx: int) -> dict[str, np.ndarray]:
        game_state: np.ndarray = np.zeros(len(GameStates), dtype = np.float32)
        game_state[GameStates[observation['gameState']].value] = 1

        hand: np.ndarray = np.zeros(52, dtype = np.float32)
        hand[observation['hands'][turn_idx][0]] = 1

        scores: np.ndarray = np.array(observation['scores'], dtype = np.float32)[:, 1]

        current_trick: np.ndarray = np.zeros((
            len(observation['hands']),
            GAME_SETTINGS['NUM_CARDS']
        ), dtype = np.float32)
        collected_cards: np.ndarray = np.zeros((
            len(observation['hands']),
            GAME_SETTINGS['NUM_CARDS']
        ), dtype = np.float32)
        for i, _hand in enumerate(observation['hands']):
            current_trick[i, _hand[3]] = 1
            collected_cards[i, _hand[2]] = 1

        exposed: np.ndarray = np.ones((
            GAME_SETTINGS['NUM_PLAYERS'],
            GAME_SETTINGS['NUM_CARDS']
        ), dtype = np.float32)
        values: dict[int, int] = {shown_card: value for shown_card, value in observation['stacks'][1]}
        for i, _hand in enumerate(observation['hands']):
            for card in _hand[1]:
                if card in values.keys():
                    exposed[i, card] = values[card]

        return {
            'game_state':       game_state,
            'hand':             hand,
            'scores':           rotate_seats(scores,            turn_idx),
            'current_trick':    rotate_seats(current_trick,     turn_idx),
            'collected_cards':  rotate_seats(collected_cards,   turn_idx),
            'exposed':          rotate_seats(exposed,           turn_idx)
        }

    def get_actor_module_type(self, game_state: str) -> str:
        if game_state.startswith('SHOW'):
            return 'SHOW'
        elif game_state.startswith('PLAY'):
            return 'PLAY'
        else:
            raise ValueError(f'Unknown game_state [{game_state}]')

    def calculate_action_mask(self, state: dict[str, np.ndarray]) -> np.ndarray:
        legal_cards = set()

        game_state = GameStates(np.argmax(state['game_state']).item()).name

        if game_state in {'SHOW_3', 'SHOW_ALL'}:
            exposed = np.any(state['exposed'] > 1, axis = 0)
            legal_cards.update(card for card in [11, 13, 36, 48] if state['hand'][card] == 1 and not exposed[card])

        elif game_state in {'PLAY_0'}:
            hand = np.where(state['hand'] == 1)[0].tolist()
            exposed = np.where(np.any(state['exposed'] > 1, axis = 0))[0].tolist()
            hidden = set(hand) - set(exposed)
            legal_cards.update(hidden)

            my_exposed = set(hand) & set(exposed)
            suit_lens = {}
            for key, group in it.groupby(sorted(hand), key = lambda e: e // 13):
                suit_lens[key] = len(list(group))

            legal_cards.update(e for e in my_exposed if suit_lens[e // 13] == 1)

        elif game_state in {'PLAY_1', 'PLAY_2', 'PLAY_3'}:
            trick = np.where(np.count_nonzero(state['leader_history'], axis = 1) != 0)[0][-1]

            assert np.count_nonzero(state['leader_history'][trick]) == 1
            leader = np.argmax(state['leader_history'][trick])

            assert np.count_nonzero(state['play_history'][trick][leader]) == 1
            trick_suit = np.argmax(state['play_history'][trick][leader]) // 13

            hand = np.where(state['hand'] == 1)[0]
            filtered_hand = hand[hand // 13 == trick_suit]

            if len(filtered_hand) == 1:
                legal_cards.update(filtered_hand.tolist())
            elif len(filtered_hand) > 1:
                exposed = np.where(np.any(state['exposed'] > 1, axis = 0))[0].tolist()
                hidden = set(filtered_hand.tolist()) - set(exposed)
                legal_cards.update(hidden)
            else:
                legal_cards.update(hand.tolist())

        else:
            raise ValueError(f'Unknown game_state [{game_state}]')

        out_dim = GAME_SETTINGS['NUM_CARDS']
        mask = np.zeros(out_dim, dtype = np.float32)
        valid = np.fromiter(legal_cards, dtype = np.intp)
        mask[valid[valid < out_dim]] = 1

        # hand = np.where(state['hand'] == 1)[0]
        # masked_hand = np.where(np.isin(hand, list(legal_cards)), 1, 0)
        # padded_hand = np.pad(masked_hand, pad_width = (0, out_dim - len(masked_hand)), mode = 'constant', constant_values = 0)

        return mask

    def action_to_commands(self, action: torch.Tensor, observation: dict, turn_idx: int) -> list[str]:
        commands: list[str] = []
        game_state = observation['gameState']

        if game_state.startswith('SHOW') or game_state.startswith('PLAY'):
            cards_to_play = set(torch.nonzero(action, as_tuple = True)[0].tolist())
            cards_to_play_idxs = [i for i, card in enumerate(observation['hands'][turn_idx][0]) if card in cards_to_play]
            if game_state.startswith('PLAY') or len(cards_to_play) != 0:
                commands.append('PLAY ' + ' '.join(str(e) for e in cards_to_play_idxs))
            if game_state.startswith('SHOW'):
                commands.append('PASS')

        return commands

    def get_value_from_state(self, state: dict[str, np.ndarray]) -> float:
        return state['scores'][0] - np.mean(state['scores'])

    def get_dummy_state(self) -> dict[str, torch.Tensor]:
        num_players = GAME_SETTINGS['NUM_PLAYERS']
        num_cards = GAME_SETTINGS['NUM_CARDS']
        num_tricks = math.ceil(num_cards / num_players)

        return {
            'game_state':       torch.zeros(1, len(GameStates)),
            'hand':             torch.zeros(1, num_cards),
            'scores':           torch.zeros(1, num_players),
            'current_trick':    torch.zeros(1, num_players * num_cards),
            'collected_cards':  torch.zeros(1, num_players * num_cards),
            'exposed':          torch.zeros(1, num_players * num_cards),
            'play_history':     torch.zeros(1, num_tricks * num_players * num_cards),
            'leader_history':   torch.zeros(1, num_tricks * num_players)
        }

class GongZhuView(PlayerView):
    def __init__(self, game_spec: GameSpec, player_id: int) -> None:
        super().__init__(player_id)

        self.game_spec = game_spec

        self.reset_game_state()

    def reset_game_state(self) -> None:
        num_tricks = math.ceil(GAME_SETTINGS['NUM_CARDS'] / GAME_SETTINGS['NUM_PLAYERS'])

        self.play_history =             np.zeros((
                                            num_tricks,
                                            GAME_SETTINGS['NUM_PLAYERS'],
                                            GAME_SETTINGS['NUM_CARDS']
                                        ), dtype = np.int8)
        self.leader_history =           np.zeros((
                                            num_tricks,
                                            GAME_SETTINGS['NUM_PLAYERS']
                                        ), dtype = np.int8)
        self.latest_observation =       None
        self.latest_state =             None
        self.cards_played =             0

    def update_from_gui_observation(self, observation: dict, turn_idx: int) -> None:
        trick: int = round(len(observation['stacks'][0]) / len(observation['turnOrder']))
        partial_state: dict[str, np.ndarray] = self.game_spec.encode_observation(observation, turn_idx)

        if observation['gameState'].startswith('PLAY_'):
            self.leader_history[trick] = 0
            self.leader_history[trick, observation['turnFirstIdx']] = 1

            for i, hand in enumerate(observation['hands']):
                self.play_history[trick, i] = 0
                self.play_history[trick, i, hand[3]] = 1

        state = partial_state | {
            'play_history':     rotate_seats(self.play_history,     turn_idx, axis = 1),
            'leader_history':   rotate_seats(self.leader_history,   turn_idx, axis = 1)
        }

        self.latest_observation = observation
        self.latest_state = state

    def update_from_console_observation(self, lines: list[str]) -> None:
        for line in lines:
            match: re.Match | None = PLAYED_CARD_PATTERN.match(line)
            if match:
                username: str; card: str
                username, card = match.groups()
                card_int: int = card_str_to_idx(card)

                if self.latest_observation is None:
                    continue

                trick: int = self.cards_played // GAME_SETTINGS['NUM_PLAYERS']
                self.cards_played += 1

                if trick >= self.play_history.shape[0]:
                    continue

                player_idx: int = self.ensure_latest_observation()['turnOrder'].index(username)
                self.play_history[trick, player_idx] = 0
                self.play_history[trick, player_idx, card_int] = 1

