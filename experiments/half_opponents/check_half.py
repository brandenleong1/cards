"""Do fp16 training opponents play like fp32 ones? Uses the real training code (games/gong_zhu/player.py).

Plays one rollout to collect real decision states, then for each --test checkpoint compares the fp32 actor (eval cache)
with the fp16 + autocast actor (training-opponent cache) on those states, and reports:
  1. how often the chosen action differs (PLAY: card; SHOW: set of shown cards)
  2. GPU memory per cached actor
  3. time per forward pass for a typical group of decisions
Run from the repo root on the GPU machine.
"""

import argparse
import gc
import glob
import os
import shutil
import sys
import tempfile
import time

parser = argparse.ArgumentParser()
parser.add_argument('--learner', required = True, help = 'x1 checkpoint whose rollout supplies the decision states')
parser.add_argument('--pool-dir', required = True, help = 'Opponent pool for that rollout')
parser.add_argument('--test', nargs = '+', required = True, help = 'Checkpoints to compare in fp32 vs fp16 (any width)')
parser.add_argument('--workers', type = int, default = 512)
parser.add_argument('--decisions', type = int, default = 16384)
parser.add_argument('--out', default = 'experiments/half_opponents/results.txt')
args = parser.parse_args()

sys.path.insert(0, 'games/gong_zhu')
import torch          # noqa: E402
import player as P    # noqa: E402

def log(line: str = '') -> None:
    print(line, flush = True)
    with open(args.out, 'a') as f:
        print(line, file = f)

scratch = tempfile.mkdtemp(prefix = 'check_half_')
for path in glob.glob(os.path.join(os.path.abspath(args.pool_dir), 'gong_zhu_player_*.pt')):
    os.symlink(path, os.path.join(scratch, os.path.basename(path)))

m = P.MultiAgentEnv(args = argparse.Namespace(
    n_workers = args.workers, timesteps_per_batch = args.decisions, device = 'cuda',
    model_dir = scratch, log_file = 'log-check.txt', opponent_sampling = 'mixed',
), mode = P.MultiAgentEnv.ModelModes.train)
m.load_checkpoint(args.learner)
m.save_checkpoint = lambda *a, **k: None

gc.collect(); gc.freeze(); gc.disable()
trajectories = m.rollout_one_batch()        # its opponents already run in fp16
states = [state for stream in trajectories['states'] for state in stream]
masks = [mask for stream in trajectories['action_masks'] for mask in stream]
batch = {k: torch.stack([state[k] for state in states]).cuda() for k in states[0]}
mask = torch.stack(masks).cuda()
is_show = batch['game_state'][:, :2].sum(dim = 1) > 0

log(f'\n=== {time.strftime("%Y-%m-%d %H:%M:%S")} | learner={args.learner} pool={args.pool_dir} | '
    f'{len(states)} decisions ({int(is_show.sum())} SHOW, {int((~is_show).sum())} PLAY)')

def actions(actor: P.ActorDict, select: torch.Tensor, module_type: str) -> torch.Tensor:
    out = []
    for start in range(0, int(select.sum()), 1024):
        inputs = {k: v[select][start:start + 1024] for k, v in batch.items()}
        out.append(m.actor_forward(actor, module_type, inputs, mask[select][start:start + 1024])[0].float())
    return torch.cat(out)

def time_forward(actor: P.ActorDict, n: int = 12, repeats: int = 200) -> float:
    inputs = {k: v[~is_show][:n] for k, v in batch.items()}
    for _ in range(20):
        m.actor_forward(actor, 'PLAY', inputs, mask[~is_show][:n])
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        m.actor_forward(actor, 'PLAY', inputs, mask[~is_show][:n])
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1000

for path in args.test:
    actor32 = m.actor_registry.get_model(path)
    actor16 = m.opponent_registry.get_model(path)
    play32, play16 = actions(actor32, ~is_show, 'PLAY'), actions(actor16, ~is_show, 'PLAY')
    show32, show16 = actions(actor32, is_show, 'SHOW'), actions(actor16, is_show, 'SHOW')
    play_changes = int((play32.argmax(dim = 1) != play16.argmax(dim = 1)).sum())
    show_changes = int((show32 != show16).any(dim = 1).sum())
    mb = lambda actor: sum(p.numel() * p.element_size() for p in actor.parameters()) / 2 ** 20
    log(f'{os.path.basename(path)} ({sum(p.numel() for p in actor32.parameters()):,} params): '
        f'PLAY changes {play_changes} / {len(play32)} ({100 * play_changes / max(1, len(play32)):.3f}%), '
        f'SHOW changes {show_changes} / {len(show32)} | GPU memory {mb(actor32):.0f} MB fp32 -> {mb(actor16):.0f} MB fp16 | '
        f'forward (12 decisions) {time_forward(actor32):.2f} ms fp32 -> {time_forward(actor16):.2f} ms fp16')

shutil.rmtree(scratch, ignore_errors = True)
