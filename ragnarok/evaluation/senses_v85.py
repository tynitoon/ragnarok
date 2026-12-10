"""v85 senses (docs/ARC4_V85_PROTOCOL_EN.md A.5, A.7, §13.3). Evaluator side.

SenseEnv85 = SenseEnv84 plus:
- `start_from(blob, S, cap)`: reset, one NOOP, restore the shared start s1 (billed 60); then cum = S(s1),
  depth = 0, trace base = the s1 state, clock start = billed now, cap = clock start + cap.
- `sandbox()`: a context in which rollouts are never billed and never traced (frames go to
  `oracle_frames`), `clone()` raises, the cap is not checked; on exit the ALE state, frame and load
  counters, anchor and since, cum, depth, true score and frames are restored exactly.
- `to_state()` / `from_state()` for checkpoints.
- the exact restore (build note 8): every restore of a handle inside a run (`restore`, the sandbox exit, the
  first restore after a resume) goes through `exact_restore`, the start handle through `start_restore`.
Trace85 records, relative to the clock start, (billed, cum, handle, true, depth, oracle frames) at every
clone that raises the best cumulative sensed rise, and `replay85` replays a handle's actions from s1 in
the same context as the live start (fresh emulator, reset, one NOOP, restore s1).

Exact restore (build note 8, 3 November 2026). ale_py 0.12.1's ALEState leaves out the TIA's current object-mask
pointers (P0, P1, M0, M1, BL, PF). After a plain restoreState the TIA draws objects and computes collision latches
with the pointers left by whatever the emulator ran before, until the ROM writes NUSIZx / RESPx / RESMx / RESMPx /
HMOVE (CTRLPF for BL and PF): a restore depended on the emulator's history (yars_revenge/A/v2s/9807 in the I-stage
first pass). In Stella's TIA every write that moves or resizes an object rebuilds its pointer from the registers,
so the emulator that reached a state holds the pointers that state's own registers give; `exact_restore` rebuilds
them from the restored state's registers (a crafted copy of the state runs a RAM routine that writes NUSIZ0,
NUSIZ1 and CTRLPF back with their own values and ends its frame at once; the state is then restored over it).
The start handle (cloned right after start_from, nothing emulated since) is the start_from emulator itself: its
restore replays start_from's context (post-construction state, reset, one NOOP step, restore s1), the context
replay85 confirms against. Billing is unchanged: a restore bills exactly LOAD_FRAMES (60); the fix's internal
emulation (one short frame, or the reset + 4 frames of the start context) uses raw ale calls, is never billed and
never advances the frame, load or oracle counters. start_from and Trace85.replay85 are unchanged.
"""
import contextlib
import pickle
import struct
import zlib

import numpy as np
from ale_py import ALEState

from ragnarok.agent_v71.env import AtariEnv
from ragnarok.evaluation.senses_v84 import LOAD_FRAMES, SenseEnv84, Spent, Trace84   # noqa: F401


def _blob_offsets(b):
    """Byte offsets, in a serialized ALE 0.12 state, of the 6502 PC, the 128 RIOT RAM cells and the TIA registers."""
    k = b.find(b"M6502")
    pc = k + struct.unpack("<i", b[k - 4:k])[0] + 5 * 4                # M6502: A X Y SP IR PC (4-byte ints)
    k2 = b.find(b"\x05\x00\x00\x00M6532") + 9
    kt = b.find(b"\x03\x00\x00\x00TIA") + 7
    assert k > 4 and k2 > 9 and kt > 7 and struct.unpack("<i", b[k2:k2 + 4])[0] == 128, "unexpected ALEState layout"
    return pc, k2 + 4, kt


def mask_rebuild_state(st):
    """A copy of ALE state `st` whose CPU runs, from RAM $80, a routine that writes NUSIZ0, NUSIZ1 and CTRLPF back with
    st's own values, so the TIA rebuilds the P0, M0, P1, M1, BL and PF pointers from st's positions, then ends its
    frame (VSYNC) before the display starts. Only used by exact_restore, which restores st over it."""
    b = bytearray(st.serialize())
    pc, ram, kt = _blob_offsets(b)
    t = struct.unpack("<54i", bytes(b[kt:kt + 216]))                   # TIA: NUSIZ0 = t[11], NUSIZ1 = t[12], CTRLPF = t[17]
    prog = [0x85, 0x02,                          # STA WSYNC: a line start, so the CTRLPF write is in the left half
            0xA9, t[11] & 0xFF, 0x85, 0x04,      # LDA #NUSIZ0, STA NUSIZ0: P0 and M0 pointers
            0xA9, t[12] & 0xFF, 0x85, 0x05,      # LDA #NUSIZ1, STA NUSIZ1: P1 and M1 pointers
            0xA9, t[17] & 0xFF, 0x85, 0x0A,      # LDA #CTRLPF, STA CTRLPF: BL and PF pointers
            0xA9, 0x02, 0x85, 0x00,              # VSYNC on
            0x85, 0x02, 0x85, 0x02,              # 2 x STA WSYNC (>= 228 colour clocks)
            0xA9, 0x00, 0x85, 0x00]              # VSYNC off: the CPU stops and the frame ends
    prog += [0x4C, 0x80 + len(prog), 0x00]       # JMP * (never reached)
    for i, v in enumerate(prog):
        b[ram + 4 * i:ram + 4 * i + 4] = struct.pack("<i", v)
    b[pc:pc + 4] = struct.pack("<i", 0x0080)
    return ALEState(bytes(b))


def exact_restore(ale, st, act):
    """restoreState(st) with the TIA mask pointers rebuilt from st's own registers, whatever the emulator ran before:
    restore mask_rebuild_state(st), emulate its one short frame (raw ale.act: never billed, never counted), restore st.
    The ALE state afterwards is st, byte for byte (RNG included)."""
    ale.restoreState(mask_rebuild_state(st))
    ale.act(act)
    ale.restoreState(st)


def start_restore(ale, boot, st, act):
    """The start handle's restore: start_from's own context replayed from `boot`, the emulator's post-construction
    state (reset, one NOOP step of 4 frames, restore s1), so the emulator is the start_from emulator itself. Raw ale
    calls: never billed, never counted."""
    ale.restoreState(boot)
    ale.reset_game()
    for _ in range(4):
        ale.act(act)
    ale.restoreState(st)


def make_blob(env):
    """The start blob of an AtariEnv at its current state: ALE state, max-pooled obs, true score, lives."""
    return pickle.dumps(dict(state=zlib.compress(pickle.dumps(env.ale.cloneState()), 1),
                             obs=zlib.compress(env.obs().tobytes(), 1), shape=env.obs().shape,
                             true=float(env._true_score), lives=int(env.ale.lives())))


class Trace85(Trace84):
    def __init__(self, stop_at=None):
        super().__init__(stop_at)
        self.start_blob, self.start_S = None, 0.0

    def on_clone(self, h, parent, since, billed, true, cum=0.0, depth=0, oracle=0):
        self.lineage[h] = (parent, since)
        base = parent if parent < 0 else self.base_of[parent]
        self.base_of[h] = base
        if cum > self.best[base]:
            self.best[base] = cum
            self.by_base[base].append((int(billed), float(cum), int(h), float(true), int(depth), int(oracle)))
            if base == self.cur and self.stop_at is not None and cum >= self.stop_at:
                self.stopped = True

    def replay85(self, h):
        """(cum, true, depth) at handle h, replayed from s1 like the live start (reset, NOOP, restore)."""
        base, acts = self.actions(h)
        b = pickle.loads(self.start_blob)
        env = AtariEnv(self.game, seed=self.seed)
        env.step(0)
        env.ale.restoreState(pickle.loads(zlib.decompress(b["state"])))
        env._true_score = b["true"]
        cum = self.start_S
        for a in acts:
            before = env._true_score
            env.step(a)
            cum += max(0.0, env._true_score - before)
        return cum, env.true_score(), len(acts)

    def to_state(self):
        return {k: getattr(self, k) for k in ("stop_at", "stopped", "by_base", "best", "lineage", "base_of", "bases",
                                              "cur", "game", "seed", "rise_billed", "rise_sizes", "n_rises",
                                              "start_blob", "start_S")}

    def from_state(self, d):
        for k, v in d.items():
            setattr(self, k, v)


class SenseEnv85(SenseEnv84):
    def __init__(self, game, seed, cap=None, trace=None, _ledger=None):
        self._sandbox = False
        self.clock_start = 0
        self.oracle_frames = 0
        self._reset_bases, self._start_h = set(), set()    # bases opened by reset(); start handles (build note 8)
        super().__init__(game, seed, cap=cap, trace=trace, _ledger=_ledger)
        self._boot = self._e.ale.cloneState()               # the post-construction state start_from resets from

    # ---------------------------------------------------------------- start
    def start_from(self, blob, S, cap=4_000_000):
        b = pickle.loads(blob)
        self._e.reset()
        self._e.step(0)
        self._e.ale.restoreState(pickle.loads(zlib.decompress(b["state"])))
        o = np.frombuffer(zlib.decompress(b["obs"]), np.uint8).reshape(b["shape"])
        self._e._prev, self._e._last = o.copy(), o.copy()
        self._e._true_score = b["true"]
        self._e.loads += 1
        self._e.frames += LOAD_FRAMES
        self._cum, self._depth = float(S), 0
        self._nbase -= 1
        if self._trace is not None:
            self._trace.on_reset(self._nbase, b["state"])
            self._trace.start_blob, self._trace.start_S = blob, float(S)
        self._anchor, self._since = self._nbase, bytearray()
        self.clock_start = self.billed
        self.oracle_frames = 0
        self._led.cap = self.clock_start + int(cap)
        return o.copy(), b["lives"]

    @property
    def billed_since_start(self):
        return self.billed - self.clock_start

    # ---------------------------------------------------------------- sandbox
    @contextlib.contextmanager
    def sandbox(self):
        """Unbilled, untraced look-ahead; everything restored on exit (A.7)."""
        assert not self._sandbox, "nested sandbox"
        e = self._e
        saved = dict(state=e.ale.cloneState(), prev=e._prev.copy(), last=e._last.copy(), true=e._true_score,
                     frames=e.frames, loads=e.loads, anchor=self._anchor, since=bytearray(self._since),
                     cum=self._cum, depth=self._depth, trace=self._trace)
        self._sandbox, self._trace = True, None
        try:
            yield self
        finally:
            self.oracle_frames += e.frames - saved["frames"]
            self._load(saved["state"], self._is_start(saved["anchor"], saved["since"]))     # A.7, build note 8
            e._prev, e._last, e._true_score = saved["prev"], saved["last"], saved["true"]
            e.frames, e.loads = saved["frames"], saved["loads"]
            self._anchor, self._since = saved["anchor"], saved["since"]
            self._cum, self._depth = saved["cum"], saved["depth"]
            self._trace, self._sandbox = saved["trace"], False

    def _check(self):
        if self._sandbox:
            return
        super()._check()

    def reset(self):
        if self._sandbox:
            raise RuntimeError("reset() is forbidden inside the sandbox")
        return super().reset()

    def free(self, h):
        if self._sandbox:
            raise RuntimeError("free() is forbidden inside the sandbox")
        super().free(h)
        self._start_h.discard(h)

    # ---------------------------------------------------------------- exact restore (build note 8)
    def _new_base(self):
        super()._new_base()
        self._reset_bases.add(self._nbase)

    def _is_start(self, anchor, since):
        """True when the emulator at (anchor, since) is the start_from emulator itself: nothing emulated since
        start_from (its base is not one opened by reset()) or since the restore or clone of a start handle."""
        return not since and (anchor in self._start_h or (anchor < 0 and anchor not in self._reset_bases))

    def _load(self, st, start=False):
        """restoreState(st), exact whatever the emulator ran before (module docstring)."""
        if start:
            start_restore(self._e.ale, self._boot, st, self._e.actions[0])
        else:
            exact_restore(self._e.ale, st, self._e.actions[0])

    def restore(self, h):
        """Back to handle h (60 billed frames) through the exact restore. Returns (obs, lives) there."""
        self._check()
        st, ob, true, lives = self._store[h]
        self._load(pickle.loads(zlib.decompress(st)), h in self._start_h)
        o = np.frombuffer(zlib.decompress(ob), np.uint8).reshape(self._shape)
        self._e._prev, self._e._last = o.copy(), o.copy()     # obs() = max(prev, last) = o
        self._e._true_score = true
        self._e.loads += 1
        self._e.frames += LOAD_FRAMES
        self._anchor, self._since = h, bytearray()
        self._cum, self._depth = self._meta[h]
        return o.copy(), lives

    def clone(self):
        if self._sandbox:
            raise RuntimeError("clone() is forbidden inside the sandbox")
        h = self._next
        self._next += 1
        st = zlib.compress(pickle.dumps(self._e.ale.cloneState()), 1)
        ob = zlib.compress(self._e.obs().tobytes(), 1)
        self._store[h] = (st, ob, self._e._true_score, self._e.ale.lives())
        self._meta[h] = (self._cum, self._depth)
        if self._is_start(self._anchor, self._since):
            self._start_h.add(h)
        if self._trace is not None:
            self._trace.on_clone(h, self._anchor, bytes(self._since), self.billed - self.clock_start,
                                 self._e._true_score, self._cum, self._depth, self.oracle_frames)
        self._anchor, self._since = h, bytearray()
        return h

    # ---------------------------------------------------------------- checkpoints
    def to_state(self):
        """§13.3, at an expansion boundary: no live ALE state and no RNG state (the next expansion restores)."""
        e = self._e
        return dict(frames=e.frames, loads=e.loads, store=dict(self._store), meta=dict(self._meta), next=self._next,
                    nbase=self._nbase, anchor=self._anchor, since=bytes(self._since), cum=self._cum,
                    depth=self._depth, clock_start=self.clock_start, oracle_frames=self.oracle_frames, cap=self._led.cap,
                    start_h=sorted(self._start_h), reset_bases=sorted(self._reset_bases))

    def from_state(self, d):
        """On a fresh SenseEnv85: reset, one NOOP (after-step context, as in a live run), then the counters. The
        first restore after it is exact (build note 8), so the resumed run continues as the uninterrupted one;
        the start context replays from this env's own post-construction state, the same as the original's."""
        e = self._e
        e.reset()
        e.step(0)
        e.frames, e.loads = d["frames"], d["loads"]
        self._store, self._meta = dict(d["store"]), dict(d["meta"])
        self._next, self._nbase, self._anchor, self._since = d["next"], d["nbase"], d["anchor"], bytearray(d["since"])
        self._cum, self._depth = d["cum"], d["depth"]
        self.clock_start, self.oracle_frames, self._led.cap = d["clock_start"], d["oracle_frames"], d["cap"]
        self._start_h = set(d.get("start_h", ()))
        self._reset_bases = set(d.get("reset_bases", self._reset_bases))
