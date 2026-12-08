"""Where does one training batch spend its time? Uses the real training code (games/gong_zhu/player.py).

Plays a scaled-down batch with training's shape (same number of envs, fewer decisions) and reports:
  1. rollout time with the real opponent pool ('mixed') vs one opponent ('latest') -- the most the opponent-pool
     speed change can save
  2. opponent forward groups per rollout step
  3. update (train_post_rollout) time
  4. cProfile of a mixed rollout and of an update: where the time goes
Rollout and update time both scale linearly with --decisions; the summary extrapolates to 65,536.

Nothing is written into --pool-dir: opponents are symlinked into a scratch dir and checkpoint saving is disabled.

Run from the repo root on the GPU machine (no training running, so the timings are clean):
    python experiments/profile_batch/profile_batch.py --checkpoint games/gong_zhu/models/model6/gong_zhu_player_700.pt --pool-dir games/gong_zhu/models/model6
Results are printed and appended to experiments/profile_batch/results.txt.
"""
from __future__ import annotations

import argparse
import asyncio
import cProfile
import gc
import glob
import io
import os
import pstats
import shutil
import sys
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument('--checkpoint', required = True, help = 'Learner checkpoint to start from')
parser.add_argument('--pool-dir', required = True, help = 'Directory whose gong_zhu_player_*.pt files form the opponent pool')
parser.add_argument('--device', default = 'cuda')
parser.add_argument('--workers', type = int, default = 64, help = 'Parallel envs (training uses -n 64)')
parser.add_argument('--decisions', type = int, default = 16384, help = 'Learner decisions per batch (training uses 65,536)')
parser.add_argument('--out', default = 'experiments/profile_batch/results.txt')
args = parser.parse_args()

sys.path.insert(0, 'games/gong_zhu')
import torch          # noqa: E402
import player as P    # noqa: E402

os.makedirs(os.path.dirname(args.out) or '.', exist_ok = True)

def log(line: str = '') -> None:
    print(line, flush = True)
    with open(args.out, 'a') as f:
        print(line, file = f)

def sync() -> None:
    if args.device.startswith('cuda'):
        torch.cuda.synchronize()

scratch = tempfile.mkdtemp(prefix = 'profile_batch_')
for path in glob.glob(os.path.join(os.path.abspath(args.pool_dir), 'gong_zhu_player_*.pt')):
    os.symlink(path, os.path.join(scratch, os.path.basename(path)))

m = P.MultiAgentEnv(args = argparse.Namespace(
    n_workers = args.workers, timesteps_per_batch = args.decisions, device = args.device,
    model_dir = scratch, log_file = 'log-profile.txt', opponent_sampling = 'mixed',
), mode = P.MultiAgentEnv.ModelModes.train)
m.load_checkpoint(args.checkpoint)
m.save_checkpoint = lambda *a, **k: None    # never write checkpoints anywhere

steps = {'steps': 0, 'groups': 0, 'pending': 0}
original_forward_and_act = m.forward_and_act
def counting_forward_and_act(pending):
    actors = {(id(m.actor if m._opponent_actors[stream] is None else m._opponent_actors[stream]), module) for stream, _, _, module in pending}
    steps['steps'] += 1
    steps['groups'] += len(actors)
    steps['pending'] += len(pending)
    return original_forward_and_act(pending)
m.forward_and_act = counting_forward_and_act

def timed_rollout(sampling: str) -> tuple[float, dict]:
    m.args.opponent_sampling = sampling
    for key in steps:
        steps[key] = 0
    sync()
    start = time.perf_counter()
    trajectories = m.rollout_one_batch()
    sync()
    return time.perf_counter() - start, trajectories

def timed_update(trajectories: dict) -> float:
    sync()
    start = time.perf_counter()
    asyncio.run(m.train_post_rollout(trajectories))
    sync()
    return time.perf_counter() - start

def profile(label: str, fn) -> None:
    profiler = cProfile.Profile()
    profiler.enable()
    fn()
    sync()
    profiler.disable()
    for sort, count in (('tottime', 20), ('cumulative', 25)):
        out = io.StringIO()
        pstats.Stats(profiler, stream = out).strip_dirs().sort_stats(sort).print_stats(count)
        lines = [line for line in out.getvalue().splitlines() if line.strip()]
        start = next(i for i, line in enumerate(lines) if line.lstrip().startswith('ncalls'))
        log(f'--- {label}: top {count} by {sort} ---')
        for line in lines[start:]:
            log(line)

log(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} | checkpoint={args.checkpoint} pool={args.pool_dir} '
    f'({len(os.listdir(scratch))} checkpoints) workers={args.workers} decisions={args.decisions}')
log(f'device {torch.cuda.get_device_name() if args.device.startswith("cuda") else args.device} | '
    f'CPU cores {os.cpu_count()} | torch threads {torch.get_num_threads()}')

start = time.perf_counter()
m.load_opponent_models()
log(f'first opponent load (reads every checkpoint once): {time.perf_counter() - start:.1f}s')

# Same garbage-collector setup as MultiAgentEnv.train(): no automatic collection (train_post_rollout runs gc.collect()
# once per batch). With collection on, rollouts here ran much slower than in training
gc.collect()
gc.freeze()
gc.disable()

m.timesteps_per_batch = 1024
timed_rollout('mixed')                      # warm-up: CUDA init, kernel selection
m.timesteps_per_batch = args.decisions

mixed_time, trajectories = timed_rollout('mixed')
mixed_steps = dict(steps)
update_time = timed_update(trajectories)
latest_time, latest_trajectories = timed_rollout('latest')
latest_steps = dict(steps)

# Rounds in progress finish after the target is reached, so a run collects more than --decisions; scale by what it collected
def collected(trajectories: dict) -> int:
    return sum(len(stream) for stream in trajectories['states'])

scale = 65536 / collected(trajectories)
latest_scale = 65536 / collected(latest_trajectories)
log(f'rollout, mixed pool : {mixed_time:6.1f}s | {collected(trajectories)} learner decisions, {mixed_steps["steps"]} steps, {mixed_steps["groups"] / max(1, mixed_steps["steps"]):.1f} forward groups/step, '
    f'{mixed_steps["pending"] / max(1, mixed_steps["steps"]):.1f} decisions/step')
log(f'rollout, one opponent: {latest_time:6.1f}s | {collected(latest_trajectories)} learner decisions, {latest_steps["steps"]} steps, {latest_steps["groups"] / max(1, latest_steps["steps"]):.1f} forward groups/step')
log(f'update (8 actor passes, 1 critic pass): {update_time:6.1f}s')
log(f'per 65,536 learner decisions: rollout {mixed_time * scale / 60:.1f} min (one opponent: {latest_time * latest_scale / 60:.1f} min), '
    f'update {update_time * scale / 60:.1f} min')

m.args.opponent_sampling = 'mixed'
profile('mixed rollout', m.rollout_one_batch)
_, trajectories = timed_rollout('mixed')
profile('update', lambda: asyncio.run(m.train_post_rollout(trajectories)))

shutil.rmtree(scratch, ignore_errors = True)
