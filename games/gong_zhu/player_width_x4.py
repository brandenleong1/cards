"""Width x4 experiment (models/test/model7/scratch_x4): runs player.py with an actor 4x as wide as model0-6's (2x model7's).

player.py takes ACTOR_CONFIG from player_spec via `from player_spec import *`, so setting it here before importing
player gives the whole run (actor construction, saved actor_config, resume check) the x4 sizes. Takes the same
command-line arguments as player.py.
"""
import asyncio

import player_spec

player_spec.ACTOR_CONFIG = player_spec.NetworkConfig(
    network_dims =          (4096, 2048, 1024, 512),
    state_encoder_dims =    (4096, 2048, 1024),
    history_hidden_dim =    1024,
    history_num_layers =    2
)

import player  # noqa: E402

if __name__ == '__main__':
    asyncio.run(player.main())
