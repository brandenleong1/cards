"""Critic generalization experiment, round 2: why does the critic generalize on SHOW states but not PLAY states?

Round 1 showed every config that fits more than one pass scoring strongly negative on unseen PLAY states, while SHOW
states stayed positive everywhere. Hypotheses tested here:
  - scores:    the raw `scores` input (running round points, often in the hundreds during PLAY, exactly 0 during SHOW)
               swamps the 0/1 card inputs and lets the critic memorize games
  - history:   the trick history makes each game unique and easy to memorize
  - bootstrap: GAE targets built from the critic's own bad values feed noise back into its targets (test: lambda = 1)
  - ridge:     a linear model on the same inputs, as a bound on how much is learnable at all

Every config is scored two ways on the next, unseen batch:
  fresh = 1 - Var(advantages) / Var(returns), exactly the training log's 'Fresh Explained Variance'
  vs MC = explained variance against the plain discounted round outcome (no bootstrapping), the same yardstick for all

Run from the repo root (reuse the rollouts across runs with --cache; ~0.3 GB per batch on disk):
    python experiments/critic_generalization/critic_exp2.py --checkpoint games/gong_zhu/models/model5/latest_model.pt \
        --cache experiments/critic_generalization/rollouts_seed0.pt
Results are printed and appended to experiments/critic_generalization/results2.txt.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required = True, help = 'Checkpoint whose actor generates the games')
parser.add_argument('--player', default = 'games/gong_zhu/player_eval.py', help = 'player module with the model5 training code')
parser.add_argument('--device', default = 'cuda')
parser.add_argument('--steps', type = int, default = 2 ** 16, help = 'Decisions per batch (training uses 2^16)')
parser.add_argument('--batches', type = int, default = 8)
parser.add_argument('--n-workers', type = int, default = 64)
parser.add_argument('--configs', default = 'base,e1,scaled,scaled_e1,noscores,nohist,mc,scaled_mc,ridge')
parser.add_argument('--cache', default = None, help = 'Save recorded rollouts here, or load them if the file exists')
parser.add_argument('--seed', type = int, default = 0)
parser.add_argument('--out', default = 'experiments/critic_generalization/results2.txt')
args = parser.parse_args()

spec = importlib.util.spec_from_file_location('player_under_test', args.player)
assert spec is not None and spec.loader is not None
P = importlib.util.module_from_spec(spec)
sys.modules['player_under_test'] = P
spec.loader.exec_module(P)
assert P.gong_zhu is not None, 'native module failed to import'

env_args = argparse.Namespace(n_workers = args.n_workers, timesteps_per_batch = args.steps, device = args.device, compile = False,
    k_factor = 32.0, opponent_sampling = 'latest', model_dir = '/tmp/critic_exp_no_opponents', log_file = 'log.txt', policy = 'plain')
m = P.MultiAgentEnv(args = env_args, mode = P.MultiAgentEnv.ModelModes.train)
m.load_checkpoint(args.checkpoint)
device = m.device

def log(line: str) -> None:
    print(line, flush = True)
    with open(args.out, 'a') as f:
        print(line, file = f)

log(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} | checkpoint={args.checkpoint} steps={args.steps} batches={args.batches} device={device}')

# ---- Record rollouts once (or load them). History tensors are 0/1, so they are stored as uint8 ----
binary_keys = {'play_history', 'leader_history', 'hand', 'current_trick', 'collected_cards', 'game_state'}

def record() -> list:
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    out = []
    for _ in range(args.batches):
        traj = m.rollout_one_batch()
        states = [s for stream in traj['states'] for s in stream]
        stacked = {key: torch.stack([s[key].flatten() for s in states]) for key in states[0]}
        stacked = {key: (v.to(torch.uint8) if key in binary_keys else v) for key, v in stacked.items()}
        rewards = np.concatenate([np.concatenate(stream) for stream in traj['rewards'] if len(stream)])
        ends = np.zeros(len(rewards), dtype = bool)
        pos = 0
        for stream in traj['rewards']:
            for episode in stream:
                pos += episode.shape[0]
                ends[pos - 1] = True
        assert pos == len(states), 'rewards and states are misaligned'
        out.append((stacked, rewards.astype(np.float32), ends))
        del traj, states
    return out

t0 = time.time()
if args.cache and os.path.exists(args.cache):
    batches = torch.load(args.cache, weights_only = False)[: args.batches]
    log(f'loaded {len(batches)} cached batches from {args.cache} in {time.time() - t0:.0f}s')
else:
    batches = record()
    log(f'recorded {len(batches)} batches x {len(batches[-1][1])} decisions in {time.time() - t0:.0f}s')
    if args.cache:
        torch.save(batches, args.cache)

def discounted(rewards: np.ndarray, ends: np.ndarray, values: np.ndarray, lam: float) -> np.ndarray:
    """GAE returns with this lambda; lam = 1 gives the plain discounted outcome regardless of values."""
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        if ends[t]:
            last = 0.0
        next_val = 0.0 if ends[t] else values[t + 1]
        delta = rewards[t] + m.gamma * next_val - values[t]
        last = delta + m.gamma * lam * last
        adv[t] = last
    return adv + values

def ev(target: np.ndarray, pred: np.ndarray) -> float:
    return float(1 - np.var(target - pred) / np.var(target))

mc_returns = [discounted(r, e, np.zeros_like(r), 1.0) for _, r, e in batches]
is_show = [s['game_state'][:, 0:2].sum(dim = 1).numpy() > 0 for s, _, _ in batches]

def transform(stacked: dict[str, torch.Tensor], idx, scores: str, history: bool) -> dict[str, torch.Tensor]:
    x = {key: (v if idx is None else v[idx]).to(device).float() for key, v in stacked.items()}
    if scores == 'scaled':
        x['scores'] = x['scores'] / 100
    elif scores == 'zero':
        x['scores'] = torch.zeros_like(x['scores'])
    if not history:
        x['play_history'] = torch.zeros_like(x['play_history'])
        x['leader_history'] = torch.zeros_like(x['leader_history'])
    return x

dummy = {k: v.to(device) for k, v in P.MultiAgentEnv.get_dummy_state().items()}

def summarize(name: str, fresh: list, vs_mc: list, fitted: float, seconds: float) -> None:
    show = np.mean([x[1] for x in vs_mc[-3:]]); play = np.mean([x[2] for x in vs_mc[-3:]])
    log(f'[{name}] fresh EV per batch: {" ".join(f"{x:+.2f}" for x in fresh)}')
    log(f'    last 3 mean: fresh {np.mean(fresh[-3:]):+.3f} | vs MC: all {np.mean([x[0] for x in vs_mc[-3:]]):+.3f}'
        f' SHOW {show:+.3f} PLAY {play:+.3f} | fitted EV after last batch {fitted:+.3f} | {seconds:.0f}s')

def run(name: str, epochs: int = 8, scores: str = 'raw', history: bool = True, mc_target: bool = False) -> None:
    lam = 1.0 if mc_target else m.gae_lambda
    torch.manual_seed(args.seed + 1)
    critic = m.create_critic().to(device)
    with torch.no_grad():
        critic(dummy)
    opt = torch.optim.Adam(critic.parameters(), lr = 3e-4)

    def predict(stacked) -> np.ndarray:
        n = next(iter(stacked.values())).shape[0]
        out = []
        with torch.no_grad():
            for start in range(0, n, 4096):
                out.append(critic(transform(stacked, slice(start, start + 4096), scores, history)).float().cpu())
        return torch.cat(out).numpy()

    fresh, vs_mc = [], []
    fitted = float('nan')
    t = time.time()
    for k in range(len(batches)):
        stacked, rewards, ends = batches[k]
        v_old = predict(stacked)
        ret = discounted(rewards, ends, v_old, lam)
        if k > 0:
            fresh.append(ev(ret, v_old))
            mc, s = mc_returns[k], is_show[k]
            vs_mc.append((ev(mc, v_old), ev(mc[s], v_old[s]), ev(mc[~s], v_old[~s])))
        if k == len(batches) - 1:
            break
        ret_t = torch.tensor(ret)
        for _ in range(epochs):
            perm = torch.randperm(len(ret))
            for start in range(0, len(perm), 256):
                idx = perm[start:start + 256]
                loss = F.huber_loss(critic(transform(stacked, idx, scores, history)), ret_t[idx].to(device), delta = 2.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt.step()
        fitted = ev(ret, predict(stacked))
    summarize(name, fresh, vs_mc, fitted, time.time() - t)

def run_ridge(name: str, alpha: float = 10.0) -> None:
    """Linear model on all raw inputs (scores / 100), fit to the plain discounted outcome of batch k, tested on k + 1."""
    t = time.time()
    keys = sorted(batches[0][0])
    def feature_chunks(stacked):
        n = next(iter(stacked.values())).shape[0]
        for start in range(0, n, 8192):
            x = transform(stacked, slice(start, start + 8192), 'scaled', True)
            cols = [x[key].double() for key in keys]
            yield slice(start, start + 8192), torch.cat(cols + [torch.ones(cols[0].shape[0], 1, device = device, dtype = torch.float64)], dim = 1)
    def predict(stacked, w) -> np.ndarray:
        return torch.cat([(X @ w).cpu() for _, X in feature_chunks(stacked)]).numpy()
    fresh, vs_mc = [], []
    w = None
    fitted = float('nan')
    for k in range(len(batches)):
        stacked = batches[k][0]
        mc, s = mc_returns[k], is_show[k]
        if w is not None:
            pred = predict(stacked, w)
            fresh.append(ev(mc, pred))
            vs_mc.append((ev(mc, pred), ev(mc[s], pred[s]), ev(mc[~s], pred[~s])))
        if k == len(batches) - 1:
            break
        y = torch.tensor(mc, device = device, dtype = torch.float64)
        xtx, xty = None, None
        for rows, X in feature_chunks(stacked):
            xtx = X.T @ X if xtx is None else xtx + X.T @ X
            xty = X.T @ y[rows] if xty is None else xty + X.T @ y[rows]
        assert xtx is not None and xty is not None
        w = torch.linalg.solve(xtx + alpha * torch.eye(xtx.shape[0], device = device, dtype = torch.float64), xty)
        fitted = ev(mc, predict(stacked, w))
    summarize(name, fresh, vs_mc, fitted, time.time() - t)

configs = {
    'base':      dict(),                                     # what model5 trained with: raw scores, 8 passes, GAE lambda 0.95
    'e1':        dict(epochs = 1),
    'scaled':    dict(scores = 'scaled'),                    # scores / 100
    'scaled_e1': dict(scores = 'scaled', epochs = 1),
    'noscores':  dict(scores = 'zero'),
    'nohist':    dict(history = False),                      # trick history zeroed (raw scores kept, to isolate history)
    'mc':        dict(mc_target = True),                     # plain discounted outcome as the target, no bootstrapping
    'scaled_mc': dict(scores = 'scaled', mc_target = True),
}
for name in args.configs.split(','):
    if name == 'ridge':
        run_ridge('ridge (linear, scores / 100, MC target)')
    else:
        run(name, **configs[name])
