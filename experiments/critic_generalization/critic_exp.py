"""Critic generalization experiment.

Question: how well does a critic trained the model5 way predict returns on games it has not seen, and which change
to its training makes that out-of-sample explained variance clearly positive?

Method: record BATCHES rollouts once with a fixed actor (no actor updates), then for each config train a fresh critic
on batches 0..BATCHES-2 in order, scoring it on each next, unseen batch before training on it. That score is the
same quantity as 'Fresh Explained Variance' in the training log: 1 - Var(advantages) / Var(returns), with GAE
computed from that critic's own values. A fixed policy is easier than real training, where the policy also drifts,
so treat these numbers as an upper bound.

Run from the repo root:
    python experiments/critic_generalization/critic_exp.py --checkpoint games/gong_zhu/models/model5/latest_model.pt
Results are printed and appended to experiments/critic_generalization/results.txt.
"""
from __future__ import annotations

import argparse
import importlib.util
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
parser.add_argument('--configs', default = 'model5,clip,clip04,e4,e2,e1,wd,early,small')
parser.add_argument('--seed', type = int, default = 0)
parser.add_argument('--out', default = 'experiments/critic_generalization/results.txt')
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

# ---- Record rollouts once. Store compactly: history tensors are 0/1, so keep them as uint8 on the CPU ----
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
binary_keys = {'play_history', 'leader_history', 'hand', 'current_trick', 'collected_cards', 'game_state'}
batches = []
t0 = time.time()
for k in range(args.batches):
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
    is_show = stacked['game_state'][:, 0:2].sum(dim = 1) > 0
    batches.append((stacked, rewards.astype(np.float32), ends, is_show))
    del traj, states
log(f'recorded {args.batches} batches x {len(batches[-1][1])} decisions in {time.time() - t0:.0f}s')

def to_device(stacked: dict[str, torch.Tensor], idx = None) -> dict[str, torch.Tensor]:
    return {key: (v if idx is None else v[idx]).to(device).float() for key, v in stacked.items()}

def predict(critic, stacked) -> torch.Tensor:
    n = next(iter(stacked.values())).shape[0]
    out = []
    with torch.no_grad():
        for start in range(0, n, 4096):
            out.append(critic(to_device(stacked, slice(start, start + 4096))).float().cpu())
    return torch.cat(out)

def gae(rewards: np.ndarray, ends: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_val = 0.0 if ends[t] else values[t + 1]
        if ends[t]:
            last = 0.0
        delta = rewards[t] + m.gamma * next_val - values[t]
        last = delta + m.gamma * m.gae_lambda * last
        adv[t] = last
    return adv, adv + values

def ev(returns: np.ndarray, values: np.ndarray) -> float:
    return float(1 - np.var(returns - values) / np.var(returns))

dummy = {k: v.to(device) for k, v in P.MultiAgentEnv.get_dummy_state().items()}

def make_critic(small: bool):
    torch.manual_seed(args.seed + 1)
    critic = P.CriticNN((512, 256, 128), (512, 256), 128, 1) if small else m.create_critic()
    critic = critic.to(device)
    with torch.no_grad():
        critic(dummy)
    return critic

def run(name: str, epochs: int = 8, lr: float = 3e-4, weight_decay: float = 0.0, clip: float | None = None,
        early_stop: bool = False, small: bool = False) -> None:
    critic = make_critic(small)
    if weight_decay:
        opt = torch.optim.AdamW(critic.parameters(), lr = lr, weight_decay = weight_decay)
    else:
        opt = torch.optim.Adam(critic.parameters(), lr = lr)
    fresh_all, fresh_show, fresh_play, fitted, epochs_used = [], [], [], [], []
    t = time.time()
    for k in range(args.batches):
        stacked, rewards, ends, is_show = batches[k]
        v_old = predict(critic, stacked).numpy()
        _adv, ret = gae(rewards, ends, v_old)
        if k > 0:
            fresh_all.append(ev(ret, v_old))
            s = is_show.numpy()
            fresh_show.append(ev(ret[s], v_old[s]))
            fresh_play.append(ev(ret[~s], v_old[~s]))
        if k == args.batches - 1:
            break

        n = len(ret)
        ret_t = torch.tensor(ret)
        v_old_t = torch.tensor(v_old)
        order = torch.randperm(n)
        train_idx, val_idx = (order[: int(0.9 * n)], order[int(0.9 * n):]) if early_stop else (order, None)
        best_val, used = float('inf'), 0
        for epoch in range(epochs):
            perm = train_idx[torch.randperm(len(train_idx))]
            critic.train()
            for start in range(0, len(perm), 256):
                idx = perm[start:start + 256]
                v_new = critic(to_device(stacked, idx))
                target = ret_t[idx].to(device)
                if clip is None:
                    loss = F.huber_loss(v_new, target, delta = 2.0)
                else:
                    v_clip = v_old_t[idx].to(device) + torch.clamp(v_new - v_old_t[idx].to(device), -clip, clip)
                    loss = torch.max(F.huber_loss(v_new, target, reduction = 'none', delta = 2.0),
                        F.huber_loss(v_clip, target, reduction = 'none', delta = 2.0)).mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
                opt.step()
            used = epoch + 1
            if early_stop:
                val_pred = predict(critic, {key: v[val_idx] for key, v in stacked.items()})
                val_loss = F.huber_loss(val_pred, ret_t[val_idx], delta = 2.0).item()
                if val_loss > best_val:
                    break
                best_val = val_loss
        epochs_used.append(used)
        fitted.append(ev(ret, predict(critic, stacked).numpy()))

    fmt = lambda xs: ' '.join(f'{x:+.2f}' for x in xs)
    log(f'[{name}] fresh EV per batch: {fmt(fresh_all)}')
    log(f'    last 3 batches mean: all {np.mean(fresh_all[-3:]):+.3f} | SHOW {np.mean(fresh_show[-3:]):+.3f} | PLAY {np.mean(fresh_play[-3:]):+.3f}'
        f' | fitted EV after last batch {fitted[-1]:+.3f} | epochs used {epochs_used} | {time.time() - t:.0f}s')

configs = {
    'model5': dict(),                                   # what model5 trained with
    'clip':   dict(clip = 0.2),                         # value clipping restored, same constant as before
    'clip04': dict(clip = 0.4),                         # same clip relative to the return spread as model4 had (~0.2 sigma)
    'e4':     dict(epochs = 4),
    'e2':     dict(epochs = 2),
    'e1':     dict(epochs = 1),
    'wd':     dict(weight_decay = 1e-2),
    'early':  dict(early_stop = True),                  # hold out 10% of each batch, stop when its loss rises
    'small':  dict(small = True),                       # ~0.6M-parameter critic instead of ~6.3M
}
for name in args.configs.split(','):
    run(name, **configs[name])
