"""How much of a round's outcome is decided by the deal itself?

Plays each seeded deal REPLAYS times with the same hands and seats, all four seats sampling from the policy (as in
training), and splits the variance of each seat's round outcome (own score minus table mean, x reward_scale) into
  - between deals: what a same-deal baseline (average over replays of that deal) would remove from the advantages
  - within a deal: what is left, i.e. what the decisions themselves change
Compare the between-deal share with the critic's ~0.05-0.08 out-of-sample explained variance.

Run from the repo root:
    python experiments/critic_generalization/deal_variance.py --checkpoint games/gong_zhu/models/model5/latest_model.pt
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required = True)
parser.add_argument('--player', default = 'games/gong_zhu/player_eval.py')
parser.add_argument('--device', default = 'cpu')
parser.add_argument('--deals', type = int, default = 200)
parser.add_argument('--replays', type = int, default = 8)
parser.add_argument('--seed', type = int, default = 0)
parser.add_argument('--learner-only', action = 'store_true', help = 'As in training: one sampling learner seat per deal, opponents play their top choice')
args = parser.parse_args()

spec = importlib.util.spec_from_file_location('player_under_test', args.player)
assert spec is not None and spec.loader is not None
P = importlib.util.module_from_spec(spec)
sys.modules['player_under_test'] = P
spec.loader.exec_module(P)

env_args = argparse.Namespace(n_workers = 1, timesteps_per_batch = 1, device = args.device, compile = False, k_factor = 32.0,
    opponent_sampling = 'latest', model_dir = '/tmp/deal_variance', log_file = 'log.txt', policy = 'plain', reset_elo = False)
m = P.MultiAgentEnv(args = env_args, mode = P.MultiAgentEnv.ModelModes.eval)
m.load_models([args.checkpoint] * m.num_agents)

def set_sampling(sampling_seats: set[int]) -> None:
    for seat, actor in enumerate(m.eval_actors):
        assert actor is not None
        actor.train(seat in sampling_seats)   # train mode samples actions; eval mode takes the top choice

rng = np.random.default_rng(args.seed)
seeds = rng.integers(0, 2 ** 32, size = args.deals)
outcomes = np.zeros((args.deals, args.replays, m.num_agents))
t = time.time()
torch.manual_seed(args.seed)
with torch.no_grad():
    for d, seed in enumerate(seeds):
        learner = d % m.num_agents
        set_sampling({learner} if args.learner_only else set(range(m.num_agents)))
        for r in range(args.replays):
            scores = np.array(m.play_eval_game(int(seed)), dtype = np.float64)
            outcomes[d, r] = (scores - scores.mean()) * m.reward_scale
        if (d + 1) % 25 == 0:
            print(f'{d + 1}/{args.deals} deals ({time.time() - t:.0f}s)', flush = True)

if args.learner_only:
    x = np.stack([outcomes[d, :, d % m.num_agents] for d in range(args.deals)])   # (deal, replay), learner seat only
else:
    x = outcomes.transpose(0, 2, 1).reshape(-1, args.replays)                     # (deal x seat, replay)
total = x.var()
within = x.var(axis = 1, ddof = 1).mean()                           # unbiased variance across replays of the same deal and seat
k = args.replays
print(f'deals={args.deals} replays={k} learner-only={args.learner_only} | outcome std {np.sqrt(total):.3f}')
print(f'share of outcome variance decided by the deal: {1 - within / total:.3f}')
print(f'share removed by a baseline = mean of the other {k - 1} replays of the same deal and seat: {1 - within * k / (k - 1) / total:.3f}')
