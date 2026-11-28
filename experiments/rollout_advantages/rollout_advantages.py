"""Would rollout-based action values give the PLAY head a cleaner policy gradient than the advantages training uses?

Rounds are played exactly like training: one sampling learner seat per env, the other three seats play the same
checkpoint's top choice. For every learner PLAY decision with more than one legal card, the deal is replayed up to that
decision and each legal card is played out --rollouts times to the end of the round with the same policies, giving
Q(s, a) for every legal card (rollouts start from the true game state, which keeps the estimate unbiased).

Methods, all on the same PLAY decisions and the PLAY head's parameters:
  rtg          - discounted return-to-go of the played round (training without a critic)
  critic       - GAE with the checkpoint's critic (what training uses now)
  roll_sample  - Q(s, played card) - V(s), with V(s) = sum_a pi(a|s) Q(s, a)
  roll_all     - all-action gradient: sum_a pi(a|s) (Q(s, a) - V(s)) grad log pi(a|s)

Gradient consistency = mean pairwise cosine between gradients from independent batches. Because the cosine grows with
batch size, each method is also converted into a noise-to-signal ratio per decision, N * (1/cos - 1), using a large
plain batch (--reference-decisions) for rtg/critic. "worth" = how many plain decisions one rollout decision is worth;
dividing by the cost ratio says whether rollouts win per unit of compute.

Run from the repo root (GPU machine):
    python experiments/rollout_advantages/rollout_advantages.py --checkpoint games/gong_zhu/models/model6/gong_zhu_player_700.pt
Results are printed and appended to experiments/rollout_advantages/results.txt.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import itertools
import os
import random
import sys
import time

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required = True, help = 'Learner actor + critic (also used as the opponent)')
parser.add_argument('--player', default = 'games/gong_zhu/player_eval.py')
parser.add_argument('--device', default = 'cuda')
parser.add_argument('--decisions', type = int, default = 2048, help = 'Learner PLAY decisions per batch with rollout values')
parser.add_argument('--batches', type = int, default = 8, help = 'Independent batches per method')
parser.add_argument('--rollouts', type = int, default = 4, help = 'Rollouts per legal card (K)')
parser.add_argument('--slots', type = int, default = 512, help = 'Native envs simulated in parallel')
parser.add_argument('--reference-decisions', type = int, default = 65536, help = 'PLAY decisions per plain reference batch (0 = skip)')
parser.add_argument('--check', type = int, default = 32, help = 'Decisions replayed with the recorded actions to verify the replay (0 = skip)')
parser.add_argument('--seed', type = int, default = 0)
parser.add_argument('--out', default = 'experiments/rollout_advantages/results.txt')
args = parser.parse_args()

spec = importlib.util.spec_from_file_location('player_under_test', args.player)
assert spec is not None and spec.loader is not None
P = importlib.util.module_from_spec(spec)
sys.modules['player_under_test'] = P
spec.loader.exec_module(P)
assert P.gong_zhu is not None, 'native module failed to import'

env_args = argparse.Namespace(n_workers = args.slots, timesteps_per_batch = args.decisions, device = args.device, compile = False,
    k_factor = 32.0, opponent_sampling = 'latest', model_dir = '/tmp/rollout_advantages', log_file = 'log.txt', policy = 'plain')
m = P.MultiAgentEnv(args = env_args, mode = P.MultiAgentEnv.ModelModes.train)
m.load_checkpoint(args.checkpoint)
learner = m.actor                                           # train mode: samples, as in training
learner.train()
opponent = m.load_actor_from_checkpoint(args.checkpoint)    # eval mode: plays its top choice
m.critic.eval()
device = m.device
play_head = learner['PLAY']
play_params = list(play_head.parameters())

NUM_SEATS = m.num_agents
NUM_CARDS = P.GAME_SETTINGS['NUM_CARDS']
SETTINGS = {'expose3': True, 'zhu_yang_man_juan': True, 'num_players': NUM_SEATS}
TRACKED = ('_latest_observation', '_latest_state', '_latest_actions', '_play_history', '_leader_history')

rng = random.Random(args.seed)
torch.manual_seed(args.seed)
os.makedirs(os.path.dirname(args.out) or '.', exist_ok = True)

def log(line: str) -> None:
    print(line, flush = True)
    with open(args.out, 'a') as f:
        print(line, file = f)

# ---------------------------------------------------------------------------------------------------------------------
# Simulation: one Slot = one native env playing (the rest of) one round
# ---------------------------------------------------------------------------------------------------------------------

class Slot:
    def __init__(self, idx: int, env, learner_seat: int, forced: list | None = None, record: bool = False, snap: bool = False) -> None:
        self.idx = idx
        self.env = env
        self.learner_seat = learner_seat
        self.forced = list(forced or [])    # learner actions to play instead of sampling, in order
        self.record = record                # keep the command log and learner decisions
        self.snap = snap                    # snapshot trackers at learner PLAY decisions (for replays)
        self.commands: list[tuple[int, str]] = []
        self.decisions: list[dict] = []
        self.done = False
        self.seed = 0

    @property
    def learner_stream(self) -> int:
        return self.idx * NUM_SEATS + self.learner_seat

def snapshot(idx: int) -> list[dict]:
    return [{name: copy.deepcopy(getattr(m, name)[idx * NUM_SEATS + seat]) for name in TRACKED} for seat in range(NUM_SEATS)]

def restore(idx: int, snap: list[dict]) -> None:
    for seat in range(NUM_SEATS):
        for name in TRACKED:
            getattr(m, name)[idx * NUM_SEATS + seat] = copy.deepcopy(snap[seat][name])

def clear_rewards(idx: int) -> None:
    for seat in range(NUM_SEATS):
        m._episode_rewards[idx * NUM_SEATS + seat] = []

def new_round(idx: int, seed: int, learner_seat: int, snap: bool) -> Slot:
    env = P.gong_zhu.Env(SETTINGS)
    env.reset(seed)
    for seat in range(NUM_SEATS):
        m.get_observation(env, idx, seat)
    m.deal_round(env, idx, fresh_game = False)
    clear_rewards(idx)
    slot = Slot(idx, env, learner_seat, record = True, snap = snap)
    slot.seed = seed
    slot.commands.append((0, 'DEAL'))
    return slot

def resume_round(idx: int, decision: dict, forced: list, record: bool = False) -> Slot:
    """Recreate the env at a recorded learner decision: replay the native commands, restore the trackers."""
    env = P.gong_zhu.Env(SETTINGS)
    env.reset(decision['seed'])
    for seat, command in decision['prefix']:
        env.apply_command(seat, command)
    restore(idx, decision['snapshot'])
    clear_rewards(idx)
    return Slot(idx, env, decision['learner_seat'], forced = forced, record = record)

def step(slots: list[Slot]) -> bool:
    groups: dict[tuple[bool, str], list] = {}
    for s in slots:
        if s.done:
            continue
        game_state = s.env.game_state()
        seat = s.env.current_seat()
        if game_state in {'SCORE', 'LEADERBOARD'} or seat < 0:
            s.done = True
            continue
        head = P.ActorNN.get_module_type_from_game_state(game_state)
        groups.setdefault((seat == s.learner_seat, head), []).append((s, seat))
    if not groups:
        return False

    for (is_learner, head), items in groups.items():
        actor = learner if is_learner else opponent
        states = [m._latest_state[s.idx * NUM_SEATS + seat] for s, seat in items]
        inputs = {k: torch.tensor(np.stack([state[k] for state in states]), dtype = torch.float32) for k in states[0]}
        masks = torch.tensor(np.stack([actor[head].calculate_action_mask(state) for state in states]))
        with torch.no_grad():
            actions, _ = actor[head]({k: v.to(device) for k, v in inputs.items()}, masks.to(device))
        actions = actions.cpu()

        for i, (s, seat) in enumerate(items):
            stream = s.idx * NUM_SEATS + seat
            action = actions[i]
            if is_learner:
                if s.forced:
                    action = s.forced.pop(0)
                if s.record:
                    s.decisions.append({
                        'head': head, 'state': {k: v[i] for k, v in inputs.items()}, 'action': action, 'mask': masks[i],
                        'prefix_len': len(s.commands), 'snapshot': snapshot(s.idx) if (s.snap and head == 'PLAY') else None,
                    })
                m._episode_rewards[stream].append(np.array([0.0]))
            for command in m.action_to_commands(action, m._latest_observation[stream], seat):
                m.apply_command(s.env, s.idx, seat, command)
                if s.record:
                    s.commands.append((seat, command))

    for s in slots:
        if not s.done:
            for seat in range(NUM_SEATS):
                m.get_observation(s.env, s.idx, seat)
    return True

def run(slots: list[Slot]) -> None:
    while step(slots):
        pass

def learner_rewards(s: Slot) -> np.ndarray:
    return np.concatenate(m._episode_rewards[s.learner_stream]).astype(np.float32)

def returns_to_go(rewards: np.ndarray) -> np.ndarray:
    out = np.zeros_like(rewards)
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + m.gamma * running
        out[t] = running
    return out

def play_rounds(play_decisions: int, snap: bool) -> list[dict]:
    """Play training-like rounds until the learner has made at least `play_decisions` PLAY decisions."""
    episodes: list[dict] = []
    count = 0
    while count < play_decisions:
        n_envs = min(args.slots, max(1, -(-(play_decisions - count) // 12)))
        m.reset()
        m._turn_order = [str(seat) for seat in range(NUM_SEATS)]
        slots = [new_round(idx, rng.getrandbits(32), rng.randrange(NUM_SEATS), snap) for idx in range(n_envs)]
        run(slots)
        for s in slots:
            rewards = learner_rewards(s)
            assert len(rewards) == len(s.decisions), f'{len(rewards)} rewards for {len(s.decisions)} learner decisions'
            for d in s.decisions:
                d['seed'] = s.seed
                d['learner_seat'] = s.learner_seat
                d['prefix'] = s.commands[:d['prefix_len']]
            episodes.append({'decisions': s.decisions, 'rewards': rewards})
            count += sum(d['head'] == 'PLAY' for d in s.decisions)
    return episodes

def one_hot(card: int) -> torch.Tensor:
    action = torch.zeros(NUM_CARDS)
    action[card] = 1.0
    return action

def rollout_values(decisions: list[dict]) -> int:
    """Fill d['q'][card] = mean discounted return over K rollouts, for every legal card of every multi-card decision."""
    jobs = []
    for di, d in enumerate(decisions):
        d['legal'] = torch.nonzero(d['mask']).flatten().tolist()
        d['q'] = {}
        if len(d['legal']) > 1:
            jobs.extend((di, card) for card in d['legal'] for _ in range(args.rollouts))
    totals: dict[tuple[int, int], list[float]] = {}
    for start in range(0, len(jobs), args.slots):
        chunk = jobs[start:start + args.slots]
        m.reset()
        m._turn_order = [str(seat) for seat in range(NUM_SEATS)]
        slots = [resume_round(idx, decisions[di], [one_hot(card)]) for idx, (di, card) in enumerate(chunk)]
        run(slots)
        for s, key in zip(slots, chunk):
            totals.setdefault(key, []).append(float(returns_to_go(learner_rewards(s))[0]))
    for (di, card), values in totals.items():
        decisions[di]['q'][card] = float(np.mean(values))
    return len(jobs)

def check_replay(episodes: list[dict], n: int) -> str:
    """Replay recorded decisions with all later learner actions forced: rewards and states must match the original round."""
    candidates = [(e, j) for e in episodes for j, d in enumerate(e['decisions']) if d['snapshot'] is not None]
    picks = rng.sample(candidates, min(n, len(candidates)))
    reward_mismatch = state_mismatch = 0
    for start in range(0, len(picks), args.slots):
        chunk = picks[start:start + args.slots]
        m.reset()
        m._turn_order = [str(seat) for seat in range(NUM_SEATS)]
        slots = [resume_round(idx, e['decisions'][j], [d['action'] for d in e['decisions'][j:]], record = True) for idx, (e, j) in enumerate(chunk)]
        run(slots)
        for s, (e, j) in zip(slots, chunk):
            if not np.allclose(learner_rewards(s), e['rewards'][j:], atol = 1e-6):
                reward_mismatch += 1
            original = e['decisions'][j:]
            if len(s.decisions) != len(original) or any(
                    not torch.equal(a['state'][k], b['state'][k]) for a, b in zip(s.decisions, original) for k in a['state']):
                state_mismatch += 1
    return f'replay check: {len(picks)} decisions, {reward_mismatch} reward mismatches, {state_mismatch} state mismatches'

# ---------------------------------------------------------------------------------------------------------------------
# Advantages and gradients
# ---------------------------------------------------------------------------------------------------------------------

def stack_states(decisions: list[dict]) -> dict[str, torch.Tensor]:
    return {k: torch.stack([d['state'][k].flatten() for d in decisions]).to(device) for k in decisions[0]['state']}

def critic_gae(episode: dict) -> np.ndarray:
    with torch.no_grad():
        values = m.critic(stack_states(episode['decisions'])).float().cpu().numpy()
    rewards = episode['rewards']
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        next_val = 0.0 if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + m.gamma * next_val - values[t]
        last = delta + m.gamma * m.gae_lambda * last
        adv[t] = last
    return adv

def play_log_probs(decisions: list[dict]) -> torch.Tensor:
    state, play_history, leader_history = P.MultiAgentEnv.serialize_state(stack_states(decisions))
    x = torch.cat([play_head.state_encoder(state), play_head.history_encoder(play_history, leader_history)], dim = -1)
    masks = torch.stack([d['mask'] for d in decisions]).to(device)
    return torch.log_softmax(play_head.network(x).masked_fill(masks == 0, -1e9), dim = -1)

def gradient(decisions: list[dict], weights: torch.Tensor) -> torch.Tensor:
    """Gradient of mean_d sum_a weights[d, a] * log pi(a | s_d) over the PLAY head."""
    play_head.zero_grad()
    n = len(decisions)
    for start in range(0, n, 1024):
        log_probs = play_log_probs(decisions[start:start + 1024])
        (-(weights[start:start + 1024].to(device) * log_probs).sum() / n).backward()
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in play_params]).cpu()

def sampled_weights(decisions: list[dict], adv: np.ndarray) -> torch.Tensor:
    adv_t = torch.tensor(adv, dtype = torch.float32)
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-9)         # per-phase normalization, as in training
    return torch.stack([d['action'] for d in decisions]) * adv_t[:, None]

def plain_advantages(episodes: list[dict]) -> tuple[list[dict], dict[str, np.ndarray]]:
    decisions, rtg, gae = [], [], []
    for e in episodes:
        ret, adv = returns_to_go(e['rewards']), critic_gae(e)
        for t, d in enumerate(e['decisions']):
            if d['head'] == 'PLAY':
                decisions.append(d)
                rtg.append(ret[t])
                gae.append(adv[t])
    return decisions, {'rtg': np.array(rtg), 'critic': np.array(gae)}

def rollout_weights(decisions: list[dict]) -> tuple[dict[str, torch.Tensor], float]:
    probs = []
    with torch.no_grad():
        for start in range(0, len(decisions), 1024):
            probs.append(play_log_probs(decisions[start:start + 1024]).exp().cpu())
    probs_t = torch.cat(probs)
    q = torch.zeros(len(decisions), NUM_CARDS)
    for i, d in enumerate(decisions):
        for card, value in d['q'].items():
            q[i, card] = value
    multi = torch.tensor([len(d['q']) > 1 for d in decisions])
    v = (probs_t * q).sum(dim = -1, keepdim = True)
    adv_all = torch.where(multi[:, None], q - v, torch.zeros_like(q)) * (torch.stack([d['mask'] for d in decisions]) > 0)
    played = torch.stack([d['action'] for d in decisions])
    adv_sampled = (adv_all * played).sum(dim = -1)
    scale = float(adv_sampled.std()) + 1e-9
    weights = {
        'roll_sample': sampled_weights(decisions, adv_sampled.numpy()),
        'roll_all': probs_t * adv_all / scale,
    }
    return weights, float(adv_sampled.var())

def consistency(grads: list[torch.Tensor]) -> tuple[float, float]:
    cosines = [torch.nn.functional.cosine_similarity(a, b, dim = 0).item() for a, b in itertools.combinations(grads, 2)]
    return float(np.mean(cosines)), float(np.std(cosines) / np.sqrt(len(cosines)))

def noise_ratio(cosine: float, n: float) -> float:
    return n * (1.0 / cosine - 1.0) if cosine > 0 else float('inf')

# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

log(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} | checkpoint={args.checkpoint} decisions/batch={args.decisions} batches={args.batches} '
    f'rollouts/card={args.rollouts} slots={args.slots} reference={args.reference_decisions}')

results: dict[str, dict] = {name: {'grads': [], 'n': []} for name in ('rtg', 'critic', 'roll_sample', 'roll_all', 'ref_rtg', 'ref_critic')}
time_plain = time_rollout = 0.0
plain_decisions = rollout_decisions = 0
var_ratios, multi_shares, jobs_per_decision = [], [], []

for batch in range(args.batches):
    t = time.time()
    episodes = play_rounds(args.decisions, snap = True)
    t_play = time.time() - t
    if batch == 0 and args.check > 0:
        log(check_replay(episodes, args.check))
    decisions, plain = plain_advantages(episodes)
    t = time.time()
    jobs = rollout_values(decisions)
    t_roll = time.time() - t
    weights, var_sampled = rollout_weights(decisions)
    for name in ('rtg', 'critic'):
        results[name]['grads'].append(gradient(decisions, sampled_weights(decisions, plain[name])))
        results[name]['n'].append(len(decisions))
    for name, w in weights.items():
        results[name]['grads'].append(gradient(decisions, w))
        results[name]['n'].append(len(decisions))
    var_ratios.append(var_sampled / float(np.var(plain['rtg'])))
    multi_shares.append(float(np.mean([len(d['q']) > 1 for d in decisions])))
    jobs_per_decision.append(jobs / len(decisions))
    time_rollout += t_play + t_roll
    rollout_decisions += len(decisions)
    log(f'batch {batch + 1}/{args.batches}: {len(decisions)} PLAY decisions, {jobs} rollouts, play {t_play:.0f}s, rollouts {t_roll:.0f}s')
    del episodes, decisions

if args.reference_decisions > 0:
    for batch in range(args.batches):
        t = time.time()
        episodes = play_rounds(args.reference_decisions, snap = False)
        time_plain += time.time() - t
        decisions, plain = plain_advantages(episodes)
        plain_decisions += len(decisions)
        for name in ('rtg', 'critic'):
            results[f'ref_{name}']['grads'].append(gradient(decisions, sampled_weights(decisions, plain[name])))
            results[f'ref_{name}']['n'].append(len(decisions))
        log(f'reference batch {batch + 1}/{args.batches}: {len(decisions)} PLAY decisions, {time.time() - t:.0f}s')
        del episodes, decisions

log(f'multi-card decisions {np.mean(multi_shares):.2f} | rollouts per decision {np.mean(jobs_per_decision):.1f} | '
    f'Var(roll_sample advantage) / Var(return-to-go) {np.mean(var_ratios):.3f}')
ratios = {}
for name, r in results.items():
    if not r['grads']:
        continue
    mean_cos, se = consistency(r['grads'])
    n = float(np.mean(r['n']))
    ratios[name] = noise_ratio(mean_cos, n)
    log(f'[{name:<11}] consistency {mean_cos:+.4f} +/- {se:.4f} at {n:.0f} decisions/batch | noise/signal per decision {ratios[name]:.3g}')

if plain_decisions > 0 and rollout_decisions > 0:
    cost = (time_rollout / rollout_decisions) / (time_plain / plain_decisions)
    log(f'cost: a rollout decision takes {cost:.0f}x the time of a plain decision')
    for base in ('ref_rtg', 'ref_critic'):
        for name in ('roll_sample', 'roll_all'):
            worth = ratios[base] / ratios[name]
            log(f'  {name} vs {base}: one decision worth {worth:.1f} plain decisions -> {worth / cost:.2f}x per unit of compute')
