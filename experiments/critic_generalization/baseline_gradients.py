"""Does a same-deal replay baseline give the actor a cleaner policy gradient than the current advantages?

For a fixed actor, compute the policy gradient (the PPO actor gradient at its first step, before any clipping) from
several independent batches, and measure how consistently those gradients point the same way: the mean pairwise
cosine similarity. A less noisy advantage estimator gives more similar gradients from independent batches. Every
method gets the same number of learner decisions per batch, so the comparison includes the cost of group methods
seeing K times fewer distinct deals.

Methods:
  none     - discounted return-to-go, no baseline (per-phase normalization still subtracts the batch mean)
  critic   - GAE with the checkpoint's critic, exactly as training computes advantages
  groupK   - deals replayed K times (same hands, learner seat and opponents); baseline = mean return-to-go at the same
             decision index over the other K - 1 replays (leave-one-out, so it stays unbiased)
Caveat: a biased estimator (GAE with a poor critic) can also look consistent; the group baseline is unbiased.

Each method is also scored per head (SHOW-only and PLAY-only gradients, from the same decisions), with each head's
share of the combined gradient's squared norm: the cosine of the combined vector is dominated by the larger head.

Rollouts match training: one sampling learner seat per env, the other three seats play an opponent checkpoint's top choice.

Run from the repo root:
    python experiments/critic_generalization/baseline_gradients.py --checkpoint games/gong_zhu/models/model5/latest_model.pt
Results are printed and appended to experiments/critic_generalization/results_gradients.txt.
"""
from __future__ import annotations

import argparse
import importlib.util
import itertools
import random
import sys
import time

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required = True, help = 'Learner actor + critic')
parser.add_argument('--opponent', default = None, help = 'Opponent checkpoint (default: same as --checkpoint)')
parser.add_argument('--player', default = 'games/gong_zhu/player_eval.py')
parser.add_argument('--device', default = 'cuda')
parser.add_argument('--decisions', type = int, default = 16384, help = 'Learner decisions per batch')
parser.add_argument('--batches', type = int, default = 8, help = 'Independent batches per method')
parser.add_argument('--envs', type = int, default = 64, help = 'Parallel envs per wave; must be divisible by every group size')
parser.add_argument('--groups', default = '4,8', help = "Group sizes K to test ('' = none)")
parser.add_argument('--seed', type = int, default = 0)
parser.add_argument('--out', default = 'experiments/critic_generalization/results_gradients.txt')
args = parser.parse_args()
group_sizes = [int(k) for k in args.groups.split(',') if k]
assert all(args.envs % k == 0 for k in group_sizes), '--envs must be divisible by every group size'

spec = importlib.util.spec_from_file_location('player_under_test', args.player)
assert spec is not None and spec.loader is not None
P = importlib.util.module_from_spec(spec)
sys.modules['player_under_test'] = P
spec.loader.exec_module(P)
assert P.gong_zhu is not None, 'native module failed to import'

env_args = argparse.Namespace(n_workers = args.envs, timesteps_per_batch = args.decisions, device = args.device, compile = False,
    k_factor = 32.0, opponent_sampling = 'latest', model_dir = '/tmp/baseline_gradients', log_file = 'log.txt', policy = 'plain')
m = P.MultiAgentEnv(args = env_args, mode = P.MultiAgentEnv.ModelModes.train)
m.load_checkpoint(args.checkpoint)
opponent = m.load_actor_from_checkpoint(args.opponent or args.checkpoint)     # eval mode: plays its top choice
m.actor.train()                                                                # learner samples, as in training
m.critic.eval()
device = m.device

def log(line: str) -> None:
    print(line, flush = True)
    with open(args.out, 'a') as f:
        print(line, file = f)

log(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} | checkpoint={args.checkpoint} decisions/batch={args.decisions} batches={args.batches} envs={args.envs}')

rng = random.Random(args.seed)
torch.manual_seed(args.seed)

def play_wave(group_size: int) -> list[list[dict]]:
    """Every env plays one round. Envs come in groups of `group_size` sharing a deal seed and learner seat.
    Returns, per group, the learner's episode in each replay: states, actions, masks and per-decision rewards."""
    m.reset()
    m._turn_order = [str(seat) for seat in range(m.num_agents)]
    n_groups = args.envs // group_size
    group_seed = [rng.getrandbits(32) for _ in range(n_groups)]
    group_seat = [rng.randrange(m.num_agents) for _ in range(n_groups)]
    envs = []
    for env_idx in range(args.envs):
        g = env_idx // group_size
        for seat in range(m.num_agents):
            m._opponent_actors[env_idx * m.num_agents + seat] = None if seat == group_seat[g] else opponent
        env = P.gong_zhu.Env({'expose3': True, 'zhu_yang_man_juan': True, 'num_players': m.num_agents})
        env.reset(group_seed[g])
        for seat in range(m.num_agents):
            m.get_observation(env, env_idx, seat)
        m.deal_round(env, env_idx, fresh_game = False)
        envs.append(env)

    done = [False] * args.envs
    while not all(done):
        pending = []
        for env_idx, env in enumerate(envs):
            if done[env_idx]:
                continue
            if env.game_state() in {'SCORE', 'LEADERBOARD'}:
                done[env_idx] = True
                continue
            seat = env.current_seat()
            if seat < 0:
                done[env_idx] = True
                continue
            pending.append((env_idx * m.num_agents + seat, env, seat, P.ActorNN.get_module_type_from_game_state(env.game_state())))
        if not pending:
            break
        with torch.no_grad():
            m.forward_and_act(pending)
        for env_idx, env in enumerate(envs):
            if not done[env_idx]:
                for seat in range(m.num_agents):
                    m.get_observation(env, env_idx, seat)

    groups = []
    for g in range(n_groups):
        replays = []
        for env_idx in range(g * group_size, (g + 1) * group_size):
            stream = env_idx * m.num_agents + group_seat[g]
            m.end_episode(stream)
            assert len(m._batch_rewards[stream]) == 1, 'expected exactly one learner episode per env per wave'
            replays.append({
                'states': m._batch_states[stream],
                'actions': m._batch_actions[stream],
                'masks': m._batch_action_masks[stream],
                'rewards': m._batch_rewards[stream][0].astype(np.float32),
            })
        groups.append(replays)
    return groups

def returns_to_go(rewards: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + m.gamma * running
        out[t] = running
    return out

def collect(group_size: int) -> list[list[dict]]:
    groups = []
    decisions = 0
    while decisions < args.decisions:
        for replays in play_wave(group_size):
            groups.append(replays)
            decisions += sum(len(r['rewards']) for r in replays)
    return groups

def stack_states(states: list[dict]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([s[key].flatten() for s in states]).to(device) for key in states[0]}

def critic_gae(rewards: np.ndarray, states: list[dict]) -> np.ndarray:
    with torch.no_grad():
        values = m.critic(stack_states(states)).float().cpu().numpy()
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_val = 0.0 if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + m.gamma * next_val - values[t]
        last = delta + m.gamma * m.gae_lambda * last
        adv[t] = last
    return adv

def advantages(groups: list[list[dict]], method: str) -> tuple[list, np.ndarray, float]:
    """Flattened (state, action, mask) samples, their advantages, and Var(advantage) / Var(return-to-go)."""
    samples, adv, rtg = [], [], []
    for replays in groups:
        g_returns = [returns_to_go(r['rewards']) for r in replays]
        total = np.zeros(0)
        if method.startswith('group'):
            lengths = {len(x) for x in g_returns}
            assert len(lengths) == 1, f'replays of one deal have different decision counts: {sorted(lengths)}'
            total = np.sum(g_returns, axis = 0)
        for i, r in enumerate(replays):
            if method == 'none':
                a = g_returns[i]
            elif method == 'critic':
                a = critic_gae(r['rewards'], r['states'])
            else:
                a = g_returns[i] - (total - g_returns[i]) / (len(replays) - 1)
            adv.append(a)
            rtg.append(g_returns[i])
            samples.extend(zip(r['states'], r['actions'], r['masks']))
    adv_all = np.concatenate(adv)
    return samples, adv_all, float(adv_all.var() / np.concatenate(rtg).var())

def policy_gradient(samples: list, adv: np.ndarray) -> torch.Tensor:
    states = stack_states([s for s, _, _ in samples])
    actions = torch.stack([a for _, a, _ in samples]).to(device)
    masks = torch.stack([mk for _, _, mk in samples]).to(device)
    adv_t = torch.tensor(adv, device = device)
    show = states['game_state'][:, 0:2].sum(dim = 1) > 0
    for phase in (show, ~show):
        if phase.sum() > 1:
            adv_t[phase] = (adv_t[phase] - adv_t[phase].mean()) / (adv_t[phase].std() + 1e-9)
    m.actor.zero_grad()
    n = len(adv)
    for start in range(0, n, 2048):
        idx = torch.arange(start, min(start + 2048, n), device = device)
        sub = {key: v[idx] for key, v in states.items()}
        for phase, head in ((show[idx], 'SHOW'), (~show[idx], 'PLAY')):
            if phase.any():
                log_probs, _ = m.actor[head].evaluate_actions(
                    {key: v[phase] for key, v in sub.items()}, actions[idx][phase], masks[idx][phase])
                (-(log_probs * adv_t[idx][phase]).sum() / n).backward()
    return {head: torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in m.actor[head].parameters()]).cpu()
            for head in ('SHOW', 'PLAY')}

def consistency(grads: list[torch.Tensor]) -> tuple[float, float]:
    cosines = [torch.nn.functional.cosine_similarity(a, b, dim = 0).item() for a, b in itertools.combinations(grads, 2)]
    return float(np.mean(cosines)), float(np.std(cosines) / np.sqrt(len(cosines)))

methods_by_group_size = {1: ['none', 'critic'], **{k: [f'group{k}'] for k in group_sizes}}
results = {method: {'grads': [], 'var_ratios': [], 'deals': []} for methods in methods_by_group_size.values() for method in methods}
for k, methods in methods_by_group_size.items():
    t = time.time()
    for _ in range(args.batches):
        groups = collect(k)
        for method in methods:
            samples, adv, var_ratio = advantages(groups, method)
            results[method]['grads'].append(policy_gradient(samples, adv))
            results[method]['var_ratios'].append(var_ratio)
            results[method]['deals'].append(len(groups))
        del groups
    log(f'recorded {args.batches} batches of deals played {k}x ({time.time() - t:.0f}s)')

for method, r in results.items():
    mean_cos, se = consistency([torch.cat([g['SHOW'], g['PLAY']]) for g in r['grads']])
    log(f'[{method:<8}] gradient consistency (mean pairwise cosine) {mean_cos:+.4f} +/- {se:.4f}'
        f' | Var(advantage)/Var(return) {np.mean(r["var_ratios"]):.3f} | distinct deals per batch {np.mean(r["deals"]):.0f}')
    for head in ('SHOW', 'PLAY'):
        head_cos, head_se = consistency([g[head] for g in r['grads']])
        share = np.mean([float(g[head].pow(2).sum() / (g['SHOW'].pow(2).sum() + g['PLAY'].pow(2).sum())) for g in r['grads']])
        log(f'    {head} only: consistency {head_cos:+.4f} +/- {head_se:.4f} | share of combined squared norm {share:.2f}')
