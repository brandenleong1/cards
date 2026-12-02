from __future__ import annotations

from abc import ABC, abstractmethod
from functools import wraps

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import torch


class GameSpec(ABC):
    def __init__(self, name: str, num_players: int, action_dim: int, actor_heads: tuple[str, ...]) -> None:
        if len(actor_heads) == 0:
            raise ValueError(f'Argument [actor_heads] must be non-empty')

        if len(set(actor_heads)) != len(actor_heads):
            raise ValueError(f'Argument [actor_heads] must contain unique elements (got {actor_heads})')

        self.name: str =                        name
        self.num_players: int =                 num_players
        self.action_dim: int =                  action_dim
        self.actor_heads: tuple[str, ...] =     tuple(actor_heads)

        self._base_initialized = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)

        if '__init__' not in cls.__dict__:
            return

        orig_init = cls.__init__

        @wraps(orig_init)
        def checked_init(self, *args: Any, **kwargs: Any) -> None:
            orig_init(self, *args, **kwargs)
            if not getattr(self, '_base_initialized', False):
                raise TypeError(f'{cls.__name__}.__init__() must call super().__init__(...)')

        cls.__init__ = checked_init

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

