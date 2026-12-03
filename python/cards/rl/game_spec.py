from __future__ import annotations

from abc import ABC, abstractmethod
from functools import wraps

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import torch


class RequiresSuperInit:
    def __init__(self) -> None:
        super().__init__()
        self._super_init_called: bool = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if '__init__' not in cls.__dict__:
            return

        orig_init = cls.__init__

        @wraps(orig_init)
        def checked_init(self, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            if not getattr(self, '_super_init_called', False):
                raise TypeError(f'{cls.__name__}.__init__() must call super().__init__(...)')

        cls.__init__ = checked_init

class GameSpec(RequiresSuperInit, ABC):
    def __init__(self, name: str, num_players: int, action_dim: int, actor_heads: tuple[str, ...]) -> None:
        super().__init__()

        if len(actor_heads) == 0:
            raise ValueError(f'Argument [actor_heads] must be non-empty')

        if len(set(actor_heads)) != len(actor_heads):
            raise ValueError(f'Argument [actor_heads] must contain unique elements (got {actor_heads})')

        self.name: str =                        name
        self.num_players: int =                 num_players
        self.action_dim: int =                  action_dim
        self.actor_heads: tuple[str, ...] =     tuple(actor_heads)

    @abstractmethod
    def new_player_view(self, player_id: int) -> PlayerView: ...

    @staticmethod
    @abstractmethod
    def serialize_state(states: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...

    @abstractmethod
    def encode_observation(self, observation: dict, turn_idx: int) -> dict[str, np.ndarray]: ...

    @abstractmethod
    def get_actor_module_type(self, game_state: str) -> str: ...

    @abstractmethod
    def calculate_action_mask(self, state: dict[str, np.ndarray]) -> np.ndarray: ...

    @abstractmethod
    def action_to_commands(self, action: torch.Tensor, observation: dict, turn_idx: int) -> list[str]: ...

    @abstractmethod
    def get_value_from_state(self, state: dict[str, np.ndarray]) -> float: ...

    @abstractmethod
    def get_dummy_state(self) -> dict[str, torch.Tensor]: ...

class PlayerView(RequiresSuperInit, ABC):
    def __init__(self, player_id: int) -> None:
        super().__init__()

        self.player_id: int =                               player_id

        self.latest_observation: dict | None =              None
        self.latest_state: dict[str, np.ndarray] | None =   None

    @abstractmethod
    def reset_game_state(self) -> None: ...

    def ensure_latest_observation(self) -> dict:
        observation = self.latest_observation
        assert observation is not None, f'No observation received yet for [{self.player_id}]'
        return observation

    def ensure_latest_state(self) -> dict[str, np.ndarray]:
        state = self.latest_state
        assert state is not None, f'No state received yet for [{self.player_id}]'
        return state

    @abstractmethod
    def update_from_gui_observation(self, observation: dict, turn_idx: int) -> None: ...

    @abstractmethod
    def update_from_console_observation(self, lines: list[str]) -> None: ...

