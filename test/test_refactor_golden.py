#!/usr/bin/env python3
"""Golden-output regression tests for the RL refactor (local only, not committed).

Record reference outputs ONCE on the pre-refactor code, then re-run after every
refactor phase; each check must reproduce the recorded outputs.

    python test/test_refactor_golden.py --record          # once, on pre-refactor code
    python test/test_refactor_golden.py                   # after each phase
    python test/test_refactor_golden.py g1 g4             # subset

    G1  actor outputs on fixed states        (checkpoint loading, network, distributions)
    G2  native eval games                    (scores + full native command trace)
    G3  one seeded CPU training batch        (rollout trace, trajectories, metrics, updated weights)
    G4  --infer websocket client             (replays a recorded server stream; no native/server needed)

Only the ADAPTER section touches player.py. As code moves during the refactor, update
the adapter -- never the fixtures. Fixtures are pure data plus private checkpoint copies.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import glob
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'test' / 'fixtures'
CHECKPOINTS = FIXTURES / 'checkpoints'

# Checkpoints pinned into the fixtures (copied at record time)
SOURCE_CHECKPOINTS = {
    'a': ROOT / 'games/gong_zhu/models/model3/gong_zhu_player_100.pt',
    'b': ROOT / 'games/gong_zhu/models/model3/gong_zhu_player_160.pt',
    'c': ROOT / 'games/gong_zhu/models/model3/gong_zhu_player_200.pt',
    'd': ROOT / 'games/gong_zhu/models/model3/gong_zhu_player_220.pt',
}

G2_SEEDS = [11, 22, 33]
G2_SEATING = ['a', 'b', 'c', 'd']
G3_SEED = 1234
G3_ARGS = ['--n-workers', '2', '--timesteps-per-batch', '1024', '--opponent-sampling', 'mixed', '--actor-lr', '2e-5']
G3_LEARNER = 'd'
G3_OPPONENTS = ['a', 'b']
G4_SEED = 44
G4_SEATING = ['d', 'c', 'b', 'a']       # seat 0 (the --infer bot) plays checkpoint d
TORCH_THREADS = 1                       # fixed for bitwise-reproducible CPU math

# The editable install rebuilds the native module on import, which needs cmake.
# Without cmake, fall back to the already-built module (it must be current!).
if shutil.which('cmake') is None and 'SKBUILD_EDITABLE_SKIP' not in os.environ:
    build_dirs = glob.glob(str(ROOT / 'build/skbuild/*'))
    if build_dirs:
        os.environ['SKBUILD_EDITABLE_SKIP'] = os.pathsep.join(build_dirs)
        print('[golden] cmake not found: using the prebuilt native module (rebuild it if native/ changed)')

warnings.filterwarnings('ignore')

import numpy as np
import torch


# =====================================================================================
# ADAPTER -- the only code that knows the player.py API. Update this as code moves.
# =====================================================================================

def adapter_import() -> Any:
    sys.path.insert(0, str(ROOT / 'games' / 'gong_zhu'))
    # The fixtures are model3-era checkpoints: keep the network sizes and actor lr they were recorded with (model7 made
    # the production actor x2 wide, fixed the critic's 1028 -> 1024 and lowered the actor lr to 1e-5)
    import player_spec
    player_spec.ACTOR_CONFIG = player_spec.NetworkConfig((1024, 512, 256, 128), (1024, 512, 256), 256, 2)
    player_spec.CRITIC_CONFIG = player_spec.NetworkConfig((2048, 1024, 512, 256, 128), (1028, 512, 256), 256, 2)
    import player
    return player


def adapter_parse_args(P: Any, argv: list[str]) -> argparse.Namespace:
    saved = sys.argv
    sys.argv = ['player.py', *argv]
    try:
        return P.parse_arguments(native_available = P.gong_zhu is not None)
    finally:
        sys.argv = saved


def adapter_eval_env(P: Any) -> Any:
    args = adapter_parse_args(P, ['--eval', '--model-dir', str(CHECKPOINTS), '--device', 'cpu'])
    env = P.MultiAgentEnv(args = args)
    env.set_mode(P.MultiAgentEnv.ModelModes.eval)
    return env


def adapter_load_actor(env: Any, path: Path) -> Any:
    return env.load_actor_from_checkpoint(str(path))


def adapter_actor_outputs(actor: Any, head: str, states: dict[str, np.ndarray], masks: np.ndarray,
                          ref_actions: np.ndarray) -> dict[str, torch.Tensor]:
    inputs = {k: torch.tensor(v, dtype = torch.float32) for k, v in states.items()}
    mask = torch.tensor(masks)
    with torch.no_grad():
        actions, log_probs = actor[head](inputs, mask)
        eval_log_probs, entropy = actor[head].evaluate_actions(inputs, torch.tensor(ref_actions), mask)
    return {'actions': actions, 'log_probs': log_probs, 'eval_log_probs': eval_log_probs, 'entropy': entropy}


def adapter_play_eval_game(env: Any, paths: list[Path], seed: int,
                           on_decision: Callable[[str, dict, np.ndarray, np.ndarray], None] | None = None) -> list[float]:
    env.load_models([str(p) for p in paths])
    if on_decision is not None:
        original = env.get_action
        def spy(seat, module_type, actor = None):
            out = original(seat, module_type, actor = actor)
            actions, _, inputs, mask = out
            on_decision(module_type, {k: v[0].cpu().numpy() for k, v in inputs.items()}, mask[0].cpu().numpy(), actions[0].cpu().numpy())
            return out
        env.get_action = spy
    try:
        return [float(s) for s in env.play_eval_game(seed)]
    finally:
        env.__dict__.pop('get_action', None)


def adapter_native_module(P: Any) -> Any:
    return P.gong_zhu


def adapter_set_native_module(P: Any, module: Any) -> None:
    P.gong_zhu = module


def adapter_train_one_batch(P: Any, model_dir: Path, learner_ckpt: Path) -> dict[str, Any]:
    args = adapter_parse_args(P, ['--train', '--model-dir', str(model_dir), '--device', 'cpu', '--seed', str(G3_SEED), *G3_ARGS])
    seed_everything(G3_SEED)
    env = P.MultiAgentEnv(args = args, mode = P.MultiAgentEnv.ModelModes.train)
    env.load_checkpoint(str(learner_ckpt))
    trajectories = env.rollout_one_batch()
    traj_digest = digest_trajectories(trajectories)
    asyncio.run(env.train_post_rollout(trajectories))
    unwrap = lambda m: getattr(m, '_orig_mod', m)
    return {
        'trajectories': traj_digest,
        'actor_params': {n: digest(p) for n, p in unwrap(env.actor).named_parameters()},
        'critic_params': {n: digest(p) for n, p in unwrap(env.critic).named_parameters()},
        'history': {k: float(v[-1]) for k, v in env.training_history.items()},
        'log': (model_dir / args.log_file).read_text().replace(str(model_dir), '<model_dir>'),
    }


def adapter_infer_client(P: Any, ckpt: Path) -> tuple[Any, Callable[[dict], Any]]:
    args = adapter_parse_args(P, ['--infer', '--model', str(ckpt), '--lobby', 'golden', '--host', 'golden_host', '--device', 'cpu'])
    env = P.MultiAgentEnv(args = args)
    env.load_checkpoint(str(ckpt))
    env.set_mode(P.MultiAgentEnv.ModelModes.infer)
    env.actor.eval()                                    # connect() does this before listening
    ws = FakeSocket()
    env.ws_list[0] = ws
    async def feed(message: dict) -> None:
        await env._handle_message(0, json.dumps(message))
    return (env, ws), feed


def adapter_infer_tracker_state(client: Any) -> dict[str, np.ndarray] | None:
    env, _ = client
    return env._player_views[0].latest_state            # None between rounds (reset on SCORE)


def adapter_infer_sent(client: Any) -> list[Any]:
    _, ws = client
    return ws.sent


# =====================================================================================
# Helpers (refactor-independent)
# =====================================================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def digest(x: Any) -> dict[str, Any]:
    t = torch.as_tensor(np.asarray(x) if not isinstance(x, torch.Tensor) else x).detach().cpu().contiguous()
    t64 = t.double()
    return {
        'shape': list(t.shape),
        'dtype': str(t.dtype),
        'sum': t64.sum().item(),
        'abs_sum': t64.abs().sum().item(),
        'sha': hashlib.sha256(t.numpy().tobytes()).hexdigest(),
    }


def digest_trajectories(traj: dict[str, list]) -> dict[str, Any]:
    out: dict[str, Any] = {'stream_lengths': [len(s) for s in traj['states']]}
    states = [state for stream in traj['states'] for state in stream]
    if states:
        for key in states[0]:
            out[f'states.{key}'] = digest(torch.stack([s[key] for s in states]))
    for key in ('actions', 'action_masks', 'log_probs'):
        items = [x for stream in traj[key] for x in stream]
        out[key] = digest(torch.stack(items)) if items else None
    for key in ('rewards', 'lens'):
        items = [np.asarray(x).ravel() for stream in traj[key] for x in stream]
        out[key] = digest(np.concatenate(items)) if items else None
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    try:
        sha = subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', '--short', 'HEAD'], text = True).strip()
        dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no'], text = True).strip()
        return sha + ('-dirty' if dirty else '')
    except Exception:
        return 'unknown'


def ckpt(name: str) -> Path:
    return CHECKPOINTS / f'{name}.pt'


class FakeSocket:
    def __init__(self) -> None:
        self.sent: list[Any] = []
        self.username: str | None = None
        self.connected: bool = False
        self.session_id: str | None = None

    async def send(self, message: str) -> None:
        msg = json.loads(message)
        msg.pop('timestamp', None)
        self.sent.append(msg)


class RecordingEnv:
    """Wraps a native Env; logs every reset/command and optionally calls hooks."""
    def __init__(self, real: Any, settings: dict, trace: list, on_apply = None, on_reset = None) -> None:
        self._real, self._trace, self._on_apply, self._on_reset = real, trace, on_apply, on_reset
        trace.append(['env', json.dumps(settings, sort_keys = True)])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)

    def reset(self, seed: int) -> Any:
        out = self._real.reset(seed)
        self._trace.append(['reset', int(seed)])
        if self._on_reset:
            self._on_reset(self._real)
        return out

    def apply_command(self, seat: int, command: str) -> Any:
        status, messages = self._real.apply_command(seat, command)
        self._trace.append(['cmd', int(seat), command, int(status)])
        if self._on_apply:
            self._on_apply(self._real, seat, command, status, messages)
        return status, messages


@contextlib.contextmanager
def recording_native(P: Any, trace: list, on_apply = None, on_reset = None):
    real = adapter_native_module(P)
    class Proxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(real, name)
        def Env(self, settings: dict) -> RecordingEnv:
            return RecordingEnv(real.Env(settings), settings, trace, on_apply, on_reset)
    adapter_set_native_module(P, Proxy())
    try:
        yield
    finally:
        adapter_set_native_module(P, real)


class Report:
    def __init__(self, name: str, atol: float, rtol: float) -> None:
        self.name, self.atol, self.rtol = name, atol, rtol
        self.fails: list[str] = []
        self.warns: list[str] = []
        self.checked = 0

    def exact(self, label: str, got: Any, expected: Any) -> None:
        self.checked += 1
        if got != expected:
            self.fails.append(f'{label}: {short(got)} != expected {short(expected)}')

    def close(self, label: str, got: float, expected: float) -> None:
        self.checked += 1
        if got == expected:
            return
        if abs(got - expected) <= self.atol + self.rtol * abs(expected):
            self.warns.append(f'{label}: {got!r} vs {expected!r} (within tolerance)')
        else:
            self.fails.append(f'{label}: {got!r} != expected {expected!r}')

    def tensor(self, label: str, got: torch.Tensor, expected: torch.Tensor) -> None:
        self.checked += 1
        got, expected = got.detach().cpu(), expected.detach().cpu()
        if got.shape != expected.shape or got.dtype != expected.dtype:
            self.fails.append(f'{label}: shape/dtype {tuple(got.shape)}/{got.dtype} != {tuple(expected.shape)}/{expected.dtype}')
        elif torch.equal(got, expected):
            return
        elif torch.allclose(got.double(), expected.double(), atol = self.atol, rtol = self.rtol, equal_nan = True):
            self.warns.append(f'{label}: max |diff| {(got.double() - expected.double()).abs().max().item():.3g} (within tolerance)')
        else:
            self.fails.append(f'{label}: max |diff| {(got.double() - expected.double()).abs().max().item():.3g}')

    def digests(self, label: str, got: dict | None, expected: dict | None) -> None:
        self.checked += 1
        if got is None or expected is None:
            if got is not expected:
                self.fails.append(f'{label}: {got} != {expected}')
            return
        if got['sha'] == expected['sha']:
            return
        if got['shape'] != expected['shape']:
            self.fails.append(f'{label}: shape {got["shape"]} != {expected["shape"]}')
            return
        bad = [k for k in ('sum', 'abs_sum')
               if abs(got[k] - expected[k]) > self.atol + self.rtol * max(1.0, abs(expected[k]))]
        (self.fails if bad else self.warns).append(
            f'{label}: not bit-identical; sum {got["sum"]:.9g} vs {expected["sum"]:.9g}' + ('' if bad else ' (within tolerance)'))

    def summary(self) -> bool:
        status = 'FAIL' if self.fails else ('PASS (with tolerance)' if self.warns else 'PASS (bit-identical)')
        print(f'[{self.name}] {status} -- {self.checked} checks, {len(self.warns)} warn, {len(self.fails)} fail')
        for line in self.fails[:15]:
            print(f'    FAIL {line}')
        for line in self.warns[:5]:
            print(f'    warn {line}')
        if len(self.fails) > 15:
            print(f'    ... {len(self.fails) - 15} more failures')
        return not self.fails


def short(x: Any, n: int = 120) -> str:
    s = repr(x)
    return s if len(s) <= n else s[:n] + '...'


def first_diff(got: list, expected: list) -> str:
    for i, (g, e) in enumerate(zip(got, expected)):
        if g != e:
            return f'first difference at index {i}: {short(g)} vs expected {short(e)}'
    return f'length {len(got)} vs expected {len(expected)}'


# =====================================================================================
# G1 -- actor outputs on fixed states
# =====================================================================================

def record_g1(P: Any, decisions: list[dict]) -> None:
    by_head: dict[str, dict[str, Any]] = {}
    for d in decisions:
        h = by_head.setdefault(d['head'], {'states': {}, 'masks': [], 'actions': []})
        for k, v in d['state'].items():
            h['states'].setdefault(k, []).append(v)
        h['masks'].append(d['mask'])
        h['actions'].append(d['action'])
    inputs = {head: {'states': {k: np.stack(v) for k, v in h['states'].items()},
                     'masks': np.stack(h['masks']), 'actions': np.stack(h['actions'])}
              for head, h in by_head.items()}
    torch.save(inputs, FIXTURES / 'g1_inputs.pt')
    env = adapter_eval_env(P)
    expected = {name: {head: adapter_actor_outputs(adapter_load_actor(env, ckpt(name)), head, x['states'], x['masks'], x['actions'])
                       for head, x in inputs.items()}
                for name in SOURCE_CHECKPOINTS}
    torch.save(expected, FIXTURES / 'g1_expected.pt')
    print(f'[G1] recorded {", ".join(f"{h}: {len(x["masks"])} states" for h, x in inputs.items())} x {len(expected)} checkpoints')


def test_g1(P: Any, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    r = Report('G1 actor outputs', atol, rtol)
    inputs = torch.load(FIXTURES / 'g1_inputs.pt', weights_only = False)
    expected = torch.load(FIXTURES / 'g1_expected.pt', weights_only = False)
    env = adapter_eval_env(P)
    for name, heads in expected.items():
        actor = adapter_load_actor(env, ckpt(name))
        for head, exp in heads.items():
            x = inputs[head]
            got = adapter_actor_outputs(actor, head, x['states'], x['masks'], x['actions'])
            for key, value in exp.items():
                r.tensor(f'{name}/{head}/{key}', got[key], value)
    return r.summary()


# =====================================================================================
# G2 -- native eval games
# =====================================================================================

def run_g2(P: Any, on_decision = None) -> dict[str, Any]:
    env = adapter_eval_env(P)
    out = {}
    for seed in G2_SEEDS:
        trace: list = []
        with recording_native(P, trace):
            scores = adapter_play_eval_game(env, [ckpt(n) for n in G2_SEATING], seed, on_decision)
        out[str(seed)] = {'scores': scores, 'trace': trace}
    return out


def record_g2(P: Any) -> list[dict]:
    decisions: list[dict] = []
    def on_decision(head, state, mask, action):
        decisions.append({'head': head, 'state': state, 'mask': mask, 'action': action})
    result = run_g2(P, on_decision)
    (FIXTURES / 'g2_expected.json').write_text(json.dumps(result))
    print(f'[G2] recorded {len(G2_SEEDS)} games: ' + ', '.join(f'seed {s}: {len(v["trace"])} native calls, scores {v["scores"]}' for s, v in result.items()))
    return decisions


def test_g2(P: Any, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    r = Report('G2 eval games', atol, rtol)
    expected = json.loads((FIXTURES / 'g2_expected.json').read_text())
    got = run_g2(P)
    for seed, exp in expected.items():
        g = json.loads(json.dumps(got[seed]))          # normalize tuples -> lists
        if g['trace'] != exp['trace']:
            r.fails.append(f'seed {seed} trace: {first_diff(g["trace"], exp["trace"])}')
        r.checked += 1
        for i, (a, b) in enumerate(zip(g['scores'], exp['scores'])):
            r.close(f'seed {seed} seat {i} score', a, b)
    return r.summary()


# =====================================================================================
# G3 -- one seeded CPU training batch
# =====================================================================================

def run_g3(P: Any) -> dict[str, Any]:
    model_dir = Path(tempfile.mkdtemp(prefix = 'golden_g3_'))
    try:
        for name in G3_OPPONENTS:
            shutil.copy(ckpt(name), model_dir / f'gong_zhu_player_{name}.pt')
        trace: list = []
        with recording_native(P, trace):
            result = adapter_train_one_batch(P, model_dir, ckpt(G3_LEARNER))
        result['trace'] = json.loads(json.dumps(trace))
        return result
    finally:
        shutil.rmtree(model_dir, ignore_errors = True)


def record_g3(P: Any) -> None:
    result = run_g3(P)
    (FIXTURES / 'g3_expected.json').write_text(json.dumps(result))
    print(f'[G3] recorded 1 batch: {sum(result["trajectories"]["stream_lengths"])} samples, '
          f'{len(result["trace"])} native calls, {len(result["actor_params"])}+{len(result["critic_params"])} param tensors')


def test_g3(P: Any, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    r = Report('G3 training batch', atol, rtol)
    exp = json.loads((FIXTURES / 'g3_expected.json').read_text())
    got = run_g3(P)
    r.checked += 1
    if got['trace'] != exp['trace']:
        r.fails.append(f'rollout trace: {first_diff(got["trace"], exp["trace"])}')
    r.exact('stream lengths', got['trajectories']['stream_lengths'], exp['trajectories']['stream_lengths'])
    for key, value in exp['trajectories'].items():
        if key != 'stream_lengths':
            r.digests(f'trajectories/{key}', got['trajectories'].get(key), value)
    for group in ('actor_params', 'critic_params'):
        r.exact(f'{group} names', sorted(got[group]), sorted(exp[group]))
        for name, value in exp[group].items():
            if name in got[group]:
                r.digests(f'{group}/{name}', got[group][name], value)
    for key, value in exp['history'].items():
        if key in got['history']:
            r.close(f'history/{key}', got['history'][key], value)
        else:
            r.fails.append(f'history/{key} missing')
    got_log, exp_log = got['log'].splitlines(), exp['log'].splitlines()
    r.checked += 1
    if got_log != exp_log:
        r.warns.append(f'log text: {first_diff(got_log, exp_log)}')    # formatting may legitimately change
    return r.summary()


# =====================================================================================
# G4 -- --infer websocket client replaying a recorded server stream
# =====================================================================================

def record_g4(P: Any) -> None:
    stream: list[dict] = []
    native_seat0: list[str] = []

    def on_reset(real):
        state = real.raw_state(0)
        stream[:] = [
            {'tag': 'receiveSessionID', 'status': 0, 'data': {'sessionID': 'golden-session'}},
            {'tag': 'receiveUsername', 'status': 1, 'data': state['turnOrder'][0]},
            {'tag': 'updateLobbies', 'data': [{'name': 'golden', 'host': 'golden_host'}]},
            {'tag': 'showLobby', 'status': 1, 'data': {'name': 'golden', 'host': 'golden_host', 'gameData': state}},
        ]

    def on_apply(real, seat, command, status, messages):
        if seat == 0 and command != 'DEAL':
            native_seat0.append(command)
        lines = [m['msg'] for m in messages if m['toAll'] or seat == 0]
        if lines:
            stream.append({'tag': 'receiveCommand', 'status': int(status), 'data': lines})
        stream.append({'tag': 'updateGUI', 'data': {'gameData': real.raw_state(0)}})

    env = adapter_eval_env(P)
    trace: list = []
    with recording_native(P, trace, on_apply = on_apply, on_reset = on_reset):
        adapter_play_eval_game(env, [ckpt(n) for n in G4_SEATING], G4_SEED)
    stream = json.loads(json.dumps(stream))
    (FIXTURES / 'g4_stream.json').write_text(json.dumps({'stream': stream, 'native_seat0_commands': native_seat0}))

    sent, snapshots = run_g4(P, stream)
    (FIXTURES / 'g4_expected.json').write_text(json.dumps({'sent': sent, 'tracker': snapshots}))
    bot = [m['data'] for m in sent if m['tag'] == 'sendCommand']
    agree = sum(a == b for a, b in zip(bot, native_seat0))
    print(f'[G4] recorded {len(stream)} server messages; bot sent {len(sent)} messages '
          f'({len(bot)} commands; {agree}/{min(len(bot), len(native_seat0))} match native seat 0 -- informational)')


def run_g4(P: Any, stream: list[dict]) -> tuple[list[Any], list[dict[str, Any] | None]]:
    # Returns every message the bot sent, plus a digest of its tracker state after each server message
    client, feed = adapter_infer_client(P, ckpt(G4_SEATING[0]))
    snapshots: list[dict[str, Any] | None] = []
    async def replay():
        for message in stream:
            await feed(message)
            state = adapter_infer_tracker_state(client)
            snapshots.append(None if state is None else {k: digest(v) for k, v in sorted(state.items())})
    asyncio.run(replay())
    return json.loads(json.dumps(adapter_infer_sent(client))), snapshots


def test_g4(P: Any, atol: float = 1e-6, rtol: float = 1e-6) -> bool:
    r = Report('G4 infer client', atol, rtol)
    stream = json.loads((FIXTURES / 'g4_stream.json').read_text())['stream']
    expected = json.loads((FIXTURES / 'g4_expected.json').read_text())
    sent, snapshots = run_g4(P, stream)
    r.checked += 1
    if sent != expected['sent']:
        r.fails.append(f'sent messages: {first_diff(sent, expected["sent"])}')
    r.exact('tracker snapshot count', len(snapshots), len(expected['tracker']))
    for i, (got, exp) in enumerate(zip(snapshots, expected['tracker'])):
        label = f'tracker after msg {i} ({stream[i]["tag"]})'
        if got is None or exp is None:
            r.exact(label, got is None, exp is None)
            continue
        r.exact(f'{label} keys', sorted(got), sorted(exp))
        for key in exp:
            if key in got:
                r.digests(f'{label}/{key}', got[key], exp[key])
    return r.summary()


# =====================================================================================
# Driver
# =====================================================================================

TESTS = {'g1': test_g1, 'g2': test_g2, 'g3': test_g3, 'g4': test_g4}


def record(P: Any, force: bool, only: list[str]) -> None:
    if (FIXTURES / 'manifest.json').exists() and not force:
        sys.exit('Fixtures already exist. Re-recording on refactored code would bless regressions; '
                 'pass --force only if you are sure this is the reference code.')
    if only:
        # partial re-record: keep existing checkpoints and other fixtures (G1 states come from G2)
        if not all(ckpt(name).exists() for name in SOURCE_CHECKPOINTS):
            sys.exit('Partial --record needs existing fixture checkpoints; run a full --record first.')
        if 'g1' in only and 'g2' not in only:
            only = ['g2', *only]
    else:
        if FIXTURES.exists():
            shutil.rmtree(FIXTURES)
        CHECKPOINTS.mkdir(parents = True)
        for name, src in SOURCE_CHECKPOINTS.items():
            shutil.copy(src, ckpt(name))
        only = list(TESTS)
    if 'g2' in only:
        decisions = record_g2(P)
        if 'g1' in only:
            record_g1(P, decisions)
    if 'g3' in only:
        record_g3(P)
    if 'g4' in only:
        record_g4(P)
    manifest = {
        'git_head': git_head(),
        'torch': torch.__version__,
        'numpy': np.__version__,
        'torch_threads': TORCH_THREADS,
        'checkpoints': {name: {'source': str(src.relative_to(ROOT)), 'sha256': sha256_file(ckpt(name))}
                        for name, src in SOURCE_CHECKPOINTS.items()},
    }
    (FIXTURES / 'manifest.json').write_text(json.dumps(manifest, indent = 2))
    print(f'Recorded fixtures at {FIXTURES.relative_to(ROOT)} (code {manifest["git_head"]})')


def check_manifest() -> None:
    manifest = json.loads((FIXTURES / 'manifest.json').read_text())
    for name, info in manifest['checkpoints'].items():
        if sha256_file(ckpt(name)) != info['sha256']:
            sys.exit(f'Fixture checkpoint {name}.pt changed since recording -- results are not comparable.')
    for key, current in (('torch', torch.__version__), ('numpy', np.__version__)):
        if manifest[key] != current:
            print(f'[golden] note: {key} {current} differs from recorded {manifest[key]}; expect tolerance-level diffs')
    print(f'[golden] fixtures recorded at {manifest["git_head"]}; current code {git_head()}')


def main() -> None:
    ap = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tests', nargs = '*', help = f'subset to run: {", ".join(TESTS)} (default: all)')
    ap.add_argument('--record', action = 'store_true', help = 'record fixtures from the current code')
    ap.add_argument('--force', action = 'store_true', help = 'allow --record to overwrite existing fixtures')
    ap.add_argument('--atol', type = float, default = 1e-6)
    ap.add_argument('--rtol', type = float, default = 1e-6)
    args = ap.parse_args()
    unknown = [t for t in args.tests if t not in TESTS]
    if unknown:
        ap.error(f'unknown test(s) {unknown}; choose from {list(TESTS)}')

    torch.set_num_threads(TORCH_THREADS)
    P = adapter_import()

    if args.record:
        record(P, args.force, args.tests)
        return

    if not (FIXTURES / 'manifest.json').exists():
        sys.exit('No fixtures; run with --record on the pre-refactor code first.')
    check_manifest()
    results = [TESTS[name](P, args.atol, args.rtol) for name in (args.tests or TESTS)]
    sys.exit(0 if all(results) else 1)


if __name__ == '__main__':
    main()
