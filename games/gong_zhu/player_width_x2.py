"""Width x2 experiment (models/test/model7/width_x2): runs player.py with the actor twice as wide.

player.py takes ACTOR_CONFIG from player_spec via `from player_spec import *`, so setting it here before importing
player gives the whole run (actor construction, saved actor_config, resume check) the x2 sizes. Takes the same
command-line arguments as player.py.
"""
import asyncio

import player_spec

player_spec.ACTOR_CONFIG = player_spec.NetworkConfig(
    network_dims =          (2048, 1024, 512, 256),
    state_encoder_dims =    (2048, 1024, 512),
    history_hidden_dim =    512,
    history_num_layers =    2
)

import player  # noqa: E402

if __name__ == '__main__':
    asyncio.run(player.main())
