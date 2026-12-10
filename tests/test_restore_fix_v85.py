"""Exact restore (build note 8): ALE 0.12.1 leaves the TIA's object-mask pointers out of its saved state, so a plain
restoreState continues with the pointers of whatever the emulator ran before. SenseEnv85 rebuilds them from the
restored state's own registers (handles, the sandbox exit, the first restore after a resume) and replays the
start_from context for the start handle.

- link 290 of yars_revenge/A/v2s/9807 (the I-stage first pass; fixture tests/data/v85_yars_link290.pkl):
  plain restore diverges from continuous play, the exact restore equals it, whatever the emulator's history;
- the start handle's restore reproduces the start_from emulator;
- smoke runs (seed 9800, §12) are byte-identical with and without the fix on breakout and qbert.
"""
import json
import os
import pathlib
import pickle
import zlib

import numpy as np
import pytest

from ragnarok.agent_v71.env import AtariEnv
from ragnarok.evaluation import senses_v85 as S85
from ragnarok.evaluation.senses_v85 import SenseEnv85, Trace85, exact_restore
from scripts import v85_job as J

CHAIN = pathlib.Path(os.environ.get(           # rebuilt with the pre-fix code f4bc6e4 (deterministic), build note 8
    "V85_YARS_CHAIN", pathlib.Path(__file__).resolve().parent / "data" / "v85_yars_link290.pkl"))
SEED = 9800


@pytest.fixture(scope="module")
def yars():
    if not CHAIN.exists():
        pytest.skip("chain_all.pkl of yars_revenge/A/v2s/9807 absent")
    return pickle.load(open(CHAIN, "rb"))


def play(env, acts):
    """Per step (RAM, rise, lives, end) on a SenseEnv85 (RAM read evaluator-side only)."""
    out = []
    for a in acts:
        _, rise, lives, end = env.step(int(a))
        out.append((bytes(env._e.ale.getRAM()), rise, lives, end))
    return out


def play_ale(e, acts):
    out = []
    for a in acts:
        b = e._true_score
        _, end = e.step(int(a))
        out.append((bytes(e.ale.getRAM()), max(0.0, e._true_score - b), e.ale.lives(), end))
    return out


def test_link290_plain_diverges_exact_restore_equals_continuous_play(yars):
    d = yars
    game, E, chain = "yars_revenge", int(d["seed"]), d["chain"]
    k = next(i for i, c in enumerate(chain) if c[0] == 8974)
    assert chain[k][1] == 8954 and chain[k][2] == bytes([10] * 6)
    env = SenseEnv85(game, seed=E, trace=Trace85())
    env.start_from(d["start_blob"], 0.0)
    for _, _, seg in chain[1:k]:
        for a in seg:
            env.step(a)
    st = env._e.ale.cloneState()
    assert st.serialize() == pickle.loads(zlib.decompress(d["stored"][8954])).serialize()
    h = env.clone()
    acts = list(chain[k][2]) + [a for _, _, seg in chain[k + 1:k + 8] for a in seg]
    truth = play(env, acts)                                    # continuous play from 8954
    # plain restore on an emulator with another history (a fresh one, NOOP): diverges at once
    e = AtariEnv(game, seed=E)
    e.step(0)
    e.ale.restoreState(st)
    plain = play_ale(e, acts)
    assert plain[0][0] != truth[0][0] and plain != truth
    # the exact restore, on that same emulator (its history: the plain branch)
    exact_restore(e.ale, st, e.actions[0])
    assert e.ale.cloneState().serialize() == st.serialize()
    assert play_ale(e, acts) == truth
    # through SenseEnv85.restore, on the live env (its history: the continuous branch) and after a resume
    o, lives = env.restore(h)
    assert play(env, acts) == truth
    ck = pickle.dumps(env.to_state())
    rng = np.random.default_rng([SEED, 290])
    for _ in range(200):
        env.step(int(rng.integers(env.n_actions)))
    env2 = SenseEnv85(game, seed=E, trace=Trace85())
    env2.from_state(pickle.loads(ck))
    env2.restore(h)
    assert play(env2, acts) == truth
    # the sandbox exit continues exactly as the live emulator would have
    env.restore(h)
    pre = play(env, acts[:3])
    with env.sandbox():
        for _ in range(40):
            env.step(int(rng.integers(env.n_actions)))
    assert pre + play(env, acts[3:]) == truth


@pytest.mark.parametrize("game", ["breakout", "qbert"])
def test_start_handle_restore_is_the_start_from_emulator(game):
    from tests.test_senses_v85 import make_start
    blob, S = make_start(game)
    rng = np.random.default_rng([SEED, 291])
    acts = [int(a) for a in rng.integers(0, 4, 300)]
    env = SenseEnv85(game, seed=SEED, trace=Trace85())
    env.start_from(blob, S)
    h0 = env.clone()
    first = play(env, acts)
    for _ in range(3):
        for _ in range(int(rng.integers(20, 200))):
            env.step(int(rng.integers(env.n_actions)))
        hx = env.clone()
        env.restore(h0)
        assert play(env, acts) == first
        env.restore(hx)
    # the boot state the start handle replays from is the post-construction state
    fresh = SenseEnv85(game, seed=SEED)
    assert fresh._boot.serialize() == env._boot.serialize()


def test_exact_restore_billing_and_counters():
    from tests.test_senses_v85 import make_start
    blob, S = make_start("breakout")
    env = SenseEnv85("breakout", seed=SEED, trace=Trace85())
    env.start_from(blob, S)
    h = env.clone()
    for _ in range(50):
        env.step(1)
    b, loads, of = env.billed, env._e.loads, env.oracle_frames
    env.restore(h)
    assert env.billed == b + S85.LOAD_FRAMES and env._e.loads == loads + 1 and env.oracle_frames == of
    b = env.billed
    with env.sandbox():
        env.step(0)
    assert env.billed == b and env.oracle_frames == of + 4


HAVE_V84 = (J.s0lib.V84 / "g1b" / "qbert_9712.npz").exists() and (J.s0lib.V84 / "g1b" / "breakout_9712.npz").exists()


@pytest.mark.skipif(not HAVE_V84, reason="v84 G1b logs absent")
@pytest.mark.parametrize("game", ["breakout", "qbert"])
def test_smoke_runs_identical_with_and_without_the_fix(game, tmp_path, monkeypatch):
    """The fix changes nothing where the artifact does not occur: a V2s smoke run with the exact restore equals the
    same run with plain restoreState everywhere (the pre-fix restore path)."""
    d = J.build_smoke(tmp_path / "smoke", game)
    cap = 60_000
    fixed = J.run(game, "A", "v2s", SEED, out=tmp_path / "fixed.json", v85=d, s0=d, cap=cap, smoke=True)
    monkeypatch.setattr(S85, "exact_restore", lambda ale, st, act: ale.restoreState(st))
    monkeypatch.setattr(S85, "start_restore", lambda ale, boot, st, act: ale.restoreState(st))
    plain = J.run(game, "A", "v2s", SEED, out=tmp_path / "plain.json", v85=d, s0=d, cap=cap, smoke=True)
    keys = ("records", "T", "T_total", "replay", "interruption", "summary", "exp", "billed", "stopped")
    assert json.dumps({k: fixed[k] for k in keys}) == json.dumps({k: plain[k] for k in keys})
    assert fixed["summary"]["expansions"] > 50 and not fixed["interruption"]
