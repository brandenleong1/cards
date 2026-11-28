"""Critic generalization experiment, round 3: does the critic generalize once it sees more distinct deals per update?

Round 2 showed even a linear model memorizing a single batch: every decision in a round shares that round's outcome,
so a batch holds only ~1,150 distinct deals here (all 4 seats are learners) and ~4,600 in real training (1 learner
seat per env). Tested here:
  - replay buffer: train the critic each update on the last B batches (1 or 2 passes), so it sees B times more deals.
    The policy is fixed in this experiment, so old batches are not stale; in real training they would be slightly off-policy.
  - ridge sweep: linear model with stronger regularization, on one batch and on all previous batches, as an estimate
    of how much of the round outcome is predictable at all from these inputs.

Every config is scored on the next, unseen batch: 'fresh' = 1 - Var(advantages) / Var(returns), as in the training log,
and 'vs MC' = explained variance against the plain discounted round outcome.

Run from the repo root (extends the round-2 cache with extra batches if --batches is larger than what is cached):
    python experiments/critic_generalization/critic_exp3.py --checkpoint games/gong_zhu/models/model5/latest_model.pt \
        --cache experiments/critic_generalization/rollouts_seed0.pt
Results are printed and appended to experiments/critic_generalization/results3.txt.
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
parser.add_argument('--batches', type = int, default = 12)
parser.add_argument('--n-workers', type = int, default = 64)
parser.add_argument('--configs', default = 'e1,nohist_e1,buf4_e1,buf4_e2,buf8_e1,buf8_nohist_e1,bufall_e1,ridge,ridge_buf')
parser.add_argument('--cache', default = None, help = 'Load recorded rollouts from here (extending them if needed) and save back')
parser.add_argument('--seed', type = int, default = 0)
parser.add_argument('--out', default = 'experiments/critic_generalization/results3.txt')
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

# ---- Load cached rollouts and record any missing batches. History tensors are 0/1, so they are stored as uint8 ----
binary_keys = {'play_history', 'leader_history', 'hand', 'current_trick', 'collected_cards', 'game_state'}

def record(count: int, seed: int) -> list:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    out = []
    for _ in range(count):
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
batches = torch.load(args.cache, weights_only = False) if args.cache and os.path.exists(args.cache) else []
log(f'loaded {len(batches)} cached batches in {time.time() - t0:.0f}s')
if len(batches) < args.batches:
    t0 = time.time()
    missing = args.batches - len(batches)
    batches += record(missing, args.seed + 1000 + len(batches))
    log(f'recorded {missing} more batches in {time.time() - t0:.0f}s')
    if args.cache:
        torch.save(batches, args.cache)
batches = batches[: args.batches]
episodes = int(batches[0][2].sum())
log(f'{len(batches)} batches; each has {len(batches[0][1])} decisions from {episodes} seat-rounds (~{episodes // 4} distinct deals)')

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

def transform(stacked: dict[str, torch.Tensor], idx, history: bool, scale_scores: bool = False) -> dict[str, torch.Tensor]:
    x = {key: (v if idx is None else v[idx]).to(device).float() for key, v in stacked.items()}
    if scale_scores:
        x['scores'] = x['scores'] / 100
    if not history:
        x['play_history'] = torch.zeros_like(x['play_history'])
        x['leader_history'] = torch.zeros_like(x['leader_history'])
    return x

dummy = {k: v.to(device) for k, v in P.MultiAgentEnv.get_dummy_state().items()}

def summarize(name: str, fresh: list, vs_mc: list, fitted: float, seconds: float) -> None:
    show = np.mean([x[1] for x in vs_mc[-3:]]); play = np.mean([x[2] for x in vs_mc[-3:]])
    log(f'[{name}] fresh EV per batch: {" ".join(f"{x:+.2f}" for x in fresh)}')
    log(f'    last 3 mean: fresh {np.mean(fresh[-3:]):+.3f} | vs MC: all {np.mean([x[0] for x in vs_mc[-3:]]):+.3f}'
        f' SHOW {show:+.3f} PLAY {play:+.3f} | fitted EV on newest batch after last update {fitted:+.3f} | {seconds:.0f}s')

def run(name: str, buffer: int = 1, epochs: int = 1, history: bool = True) -> None:
    """Each update trains on the last `buffer` batches (0 = all so far), with GAE targets recomputed from the current critic."""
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
                out.append(critic(transform(stacked, slice(start, start + 4096), history)).float().cpu())
        return torch.cat(out).numpy()

    fresh, vs_mc = [], []
    fitted = float('nan')
    t = time.time()
    for k in range(len(batches)):
        stacked, rewards, ends = batches[k]
        v_old = predict(stacked)
        ret = discounted(rewards, ends, v_old, m.gae_lambda)
        if k > 0:
            fresh.append(ev(ret, v_old))
            mc, s = mc_returns[k], is_show[k]
            vs_mc.append((ev(mc, v_old), ev(mc[s], v_old[s]), ev(mc[~s], v_old[~s])))
        if k == len(batches) - 1:
            break

        window = range(0 if buffer == 0 else max(0, k - buffer + 1), k + 1)
        targets = {j: torch.tensor(ret if j == k else discounted(batches[j][1], batches[j][2], predict(batches[j][0]), m.gae_lambda)) for j in window}
        samples = torch.cat([torch.stack([torch.full((len(targets[j]),), j), torch.arange(len(targets[j]))], dim = 1) for j in window])
        for _ in range(epochs):
            order = samples[torch.randperm(len(samples))]
            for start in range(0, len(order), 256):
                chunk = order[start:start + 256]
                parts = [(j, chunk[chunk[:, 0] == j, 1]) for j in window]
                parts = [(j, rows) for j, rows in parts if len(rows)]
                inputs = [transform(batches[j][0], rows, history) for j, rows in parts]
                x = {key: torch.cat([inp[key] for inp in inputs]) for key in inputs[0]}
                y = torch.cat([targets[j][rows] for j, rows in parts]).to(device)
                loss = F.huber_loss(critic(x), y, delta = 2.0)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt.step()
        fitted = ev(ret, predict(stacked))
    summarize(name, fresh, vs_mc, fitted, time.time() - t)

# ---- Ridge: per-batch X^T X and X^T y are cached, so buffered fits are just sums ----
keys = sorted(batches[0][0])

def feature_chunks(stacked):
    n = next(iter(stacked.values())).shape[0]
    for start in range(0, n, 8192):
        x = transform(stacked, slice(start, start + 8192), True, scale_scores = True)
        cols = [x[key].double() for key in keys]
        yield slice(start, start + 8192), torch.cat(cols + [torch.ones(cols[0].shape[0], 1, device = device, dtype = torch.float64)], dim = 1)

gram_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

def gram(k: int) -> tuple[torch.Tensor, torch.Tensor]:
    if k not in gram_cache:
        y = torch.tensor(mc_returns[k], device = device, dtype = torch.float64)
        xtx, xty = None, None
        for rows, X in feature_chunks(batches[k][0]):
            xtx = X.T @ X if xtx is None else xtx + X.T @ X
            xty = X.T @ y[rows] if xty is None else xty + X.T @ y[rows]
        assert xtx is not None and xty is not None
        gram_cache[k] = (xtx, xty)
    return gram_cache[k]

def ridge_predict(stacked, w) -> np.ndarray:
    return torch.cat([(X @ w).cpu() for _, X in feature_chunks(stacked)]).numpy()

def run_ridge(name: str, alpha: float, use_all_previous: bool) -> None:
    t = time.time()
    fresh, vs_mc = [], []
    fitted = float('nan')
    for k in range(len(batches) - 1):
        window = range(0, k + 1) if use_all_previous else range(k, k + 1)
        xtx, xty = gram(window[0])
        for j in window[1:]:
            xtx = xtx + gram(j)[0]
            xty = xty + gram(j)[1]
        w = torch.linalg.solve(xtx + alpha * len(window) * torch.eye(xtx.shape[0], device = device, dtype = torch.float64), xty)
        fitted = ev(mc_returns[k], ridge_predict(batches[k][0], w))
        pred = ridge_predict(batches[k + 1][0], w)
        mc, s = mc_returns[k + 1], is_show[k + 1]
        fresh.append(ev(mc, pred))
        vs_mc.append((ev(mc, pred), ev(mc[s], pred[s]), ev(mc[~s], pred[~s])))
    summarize(name, fresh, vs_mc, fitted, time.time() - t)

configs = {
    'e1':             dict(),
    'nohist_e1':      dict(history = False),
    'buf4_e1':        dict(buffer = 4),
    'buf4_e2':        dict(buffer = 4, epochs = 2),
    'buf8_e1':        dict(buffer = 8),
    'buf8_nohist_e1': dict(buffer = 8, history = False),
    'bufall_e1':      dict(buffer = 0),
}
for name in args.configs.split(','):
    if name == 'ridge':
        for alpha in (1e1, 1e2, 1e3, 1e4, 1e5):
            run_ridge(f'ridge one batch, alpha {alpha:g}', alpha, use_all_previous = False)
    elif name == 'ridge_buf':
        for alpha in (1e2, 1e3, 1e4):
            run_ridge(f'ridge all previous batches, alpha {alpha:g} per batch', alpha, use_all_previous = True)
    else:
        run(name, **configs[name])
