"""Raw 256-byte untokenized continual stream habitats for Zygote v0.2.

Both habitats emit raw byte IDs in `0..255` (random chance = `1/256 = 0.39%`) and
share unified punctuation syntax for facts (`=`) vs unrevealed exam queries (`?`),
with zero hardcoded byte IDs inside the model:

- Habitat A (`ByteKVRebindEnv`): volatile 12-key key-value stream (`=K:V;` vs `?K:;`)
  with periodic full context wipes (Sessions 1-3 contain NO values!) and live
  multi-regime rebinding where all 12 keys mutate to new values.
- Habitat B (`ByteDelayedFrameEnv`): variable-delay multi-byte bracketed motif stream
  (`[<tag><5..7 distractors>=]:V;` vs `[<tag><5..7 distractors>?]:;`) testing prefrontal
  working-memory persistence across non-zero ASCII distractors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

VOCAB_BYTES = 256
KEYS: list[int] = [ord("A") + i for i in range(12)]      # 12 symbolic keys 'A'..'L'
FRAME_TAGS: list[int] = [ord("A") + i for i in range(8)]  # 8 frame tag keys 'A'..'H'
VAL_POOL: list[int] = (
    [ord("0") + i for i in range(10)]
    + [ord("a") + i for i in range(26)]
    + [ord("A") + i for i in range(26)]
)  # 62 alphanumeric value bytes; models predict over ALL 256 bytes!
DISTRACTORS: list[int] = [ord("."), ord("-"), ord("~"), ord("_"), ord("*"), ord("+")]

BYTE_EQ = ord("=")
BYTE_Q = ord("?")
BYTE_COLON = ord(":")
BYTE_SEMI = ord(";")
BYTE_LBRACK = ord("[")
BYTE_RBRACK = ord("]")


@dataclass
class ByteStreamEpisode:
    """Pre-generated synchronized 256-byte stream for fair batched evaluation."""

    bytes_seq: np.ndarray            # [T] int32 input byte at step t
    next_bytes: np.ndarray           # [T] int32 actual next byte fed at t+1 (never leaks query answers!)
    target_bytes: np.ndarray         # [T] int32 ground-truth target byte where scored_mask is True
    scored_mask: np.ndarray          # [T] bool
    in_session_mask: np.ndarray      # [T] bool (Habitat A Session 0 queries)
    post_wipe_mask: np.ndarray       # [T] bool (Habitat A Sessions 1..3 post-wipe queries)
    reset_mask: np.ndarray           # [T] bool (True at start of wiped session / new frame)
    regime_id: np.ndarray            # [T] int32
    session_id: np.ndarray           # [T] int32


def _sample_fresh_mapping(
    rng: np.random.Generator,
    keys: list[int],
    prev_map: dict[int, int] | None = None,
) -> dict[int, int]:
    mapping: dict[int, int] = {}
    used_vals = set()
    for k in keys:
        old = prev_map.get(k) if prev_map is not None else None
        candidates = [v for v in VAL_POOL if v != old and v not in used_vals]
        if not candidates:
            candidates = [v for v in VAL_POOL if v != old]
        v = int(rng.choice(candidates))
        mapping[k] = v
        used_vals.add(v)
    return mapping


def build_kv_rebind_episode(
    n_regimes: int = 3,
    n_post_wipe_sessions: int = 3,
    exposure_passes: int = 2,
    queries_per_session: int = 8,
    seed: int = 0,
) -> ByteStreamEpisode:
    """Habitat A: Volatile 256-byte key-value rebinding with post-wipe exams.

    In every regime:
      - Session 0: `exposure_passes` shuffled passes of `=K:V;` + `queries_per_session`
        unrevealed `?K:;` queries (before any context wipe).
      - Sessions 1..n_post_wipe_sessions: full `reset_transient` at step 0, then
        `queries_per_session` unrevealed `?K:;` exam queries (NO `V` anywhere!).
    """
    rng = np.random.default_rng(seed)
    seq: list[int] = []
    nxt: list[int] = []
    tgt: list[int] = []
    scored: list[bool] = []
    in_sess: list[bool] = []
    post_wipe: list[bool] = []
    resets: list[bool] = []
    regimes: list[int] = []
    sessions: list[int] = []

    prev_map: dict[int, int] | None = None
    for r in range(n_regimes):
        mapping = _sample_fresh_mapping(rng, KEYS, prev_map)
        prev_map = mapping

        # Session 0: assignments + in-session queries
        s0_reset = (r == 0)
        first_in_s0 = True
        for _ in range(exposure_passes):
            order = list(KEYS)
            rng.shuffle(order)
            for k in order:
                v = mapping[k]
                pkt = [BYTE_EQ, k, BYTE_COLON, v, BYTE_SEMI]
                for i in range(4):
                    seq.append(pkt[i])
                    nxt.append(pkt[i + 1])
                    tgt.append(pkt[i + 1])
                    scored.append(False)
                    in_sess.append(False)
                    post_wipe.append(False)
                    resets.append(s0_reset and first_in_s0)
                    regimes.append(r)
                    sessions.append(0)
                    first_in_s0 = False
                # Trailing ';' boundary token -> next packet begins with '=' or '?'
                seq.append(BYTE_SEMI)
                nxt.append(BYTE_EQ)
                tgt.append(BYTE_EQ)
                scored.append(False)
                in_sess.append(False)
                post_wipe.append(False)
                resets.append(False)
                regimes.append(r)
                sessions.append(0)

        q_keys = list(rng.choice(KEYS, size=queries_per_session, replace=False))
        for k in q_keys:
            v = mapping[int(k)]
            pkt = [BYTE_Q, int(k), BYTE_COLON, BYTE_SEMI]
            for i in range(3):
                is_q = (i == 2)  # ':' predicts V; actual next byte in stream is ';'
                seq.append(pkt[i])
                nxt.append(pkt[i + 1])
                tgt.append(v if is_q else pkt[i + 1])
                scored.append(is_q)
                in_sess.append(is_q)
                post_wipe.append(False)
                resets.append(False)
                regimes.append(r)
                sessions.append(0)

        # Sessions 1..n_post_wipe_sessions: wiped context exam sessions!
        for s_idx in range(1, n_post_wipe_sessions + 1):
            q_keys = list(rng.choice(KEYS, size=queries_per_session, replace=False))
            first_in_sess = True
            for k in q_keys:
                v = mapping[int(k)]
                pkt = [BYTE_Q, int(k), BYTE_COLON, BYTE_SEMI]
                for i in range(3):
                    is_q = (i == 2)
                    seq.append(pkt[i])
                    nxt.append(pkt[i + 1])
                    tgt.append(v if is_q else pkt[i + 1])
                    scored.append(is_q)
                    in_sess.append(False)
                    post_wipe.append(is_q)
                    resets.append(first_in_sess)
                    regimes.append(r)
                    sessions.append(s_idx)
                    first_in_sess = False

    return ByteStreamEpisode(
        bytes_seq=np.asarray(seq, dtype=np.int32),
        next_bytes=np.asarray(nxt, dtype=np.int32),
        target_bytes=np.asarray(tgt, dtype=np.int32),
        scored_mask=np.asarray(scored, dtype=bool),
        in_session_mask=np.asarray(in_sess, dtype=bool),
        post_wipe_mask=np.asarray(post_wipe, dtype=bool),
        reset_mask=np.asarray(resets, dtype=bool),
        regime_id=np.asarray(regimes, dtype=np.int32),
        session_id=np.asarray(sessions, dtype=np.int32),
    )


def build_delayed_frame_episode(
    n_regimes: int = 2,
    exposure_passes: int = 2,
    queries_per_regime: int = 12,
    delay_range: tuple[int, int] = (5, 7),
    seed: int = 1,
) -> ByteStreamEpisode:
    """Habitat B: Variable-delay multi-byte bracketed motif stream.

    - Exposure frame: `['[', tag, d_1..d_L, '=', ']', ':', V, ';']`
    - Query frame:    `['[', tag, d_1..d_L, '?', ']', ':', ';']`
    At `':'`, `tag` was `L + 3` (`8..10`) steps earlier behind real ASCII distractors.
    `reset_mask` fires at `'['` so each frame is a clean working-memory trial while
    physical synapses carry learned tag->V bindings across frames.
    """
    rng = np.random.default_rng(seed)
    seq: list[int] = []
    nxt: list[int] = []
    tgt: list[int] = []
    scored: list[bool] = []
    in_sess: list[bool] = []
    post_wipe: list[bool] = []
    resets: list[bool] = []
    regimes: list[int] = []
    sessions: list[int] = []

    prev_map: dict[int, int] | None = None
    for r in range(n_regimes):
        mapping = _sample_fresh_mapping(rng, FRAME_TAGS, prev_map)
        prev_map = mapping

        # Exposure frames
        for _ in range(exposure_passes):
            order = list(FRAME_TAGS)
            rng.shuffle(order)
            for tag in order:
                v = mapping[tag]
                d_len = int(rng.integers(delay_range[0], delay_range[1] + 1))
                dists = [int(rng.choice(DISTRACTORS)) for _ in range(d_len)]
                frame = [BYTE_LBRACK, tag] + dists + [BYTE_EQ, BYTE_RBRACK, BYTE_COLON, v, BYTE_SEMI]
                for i in range(len(frame) - 1):
                    seq.append(frame[i])
                    nxt.append(frame[i + 1])
                    tgt.append(frame[i + 1])
                    scored.append(False)
                    in_sess.append(False)
                    post_wipe.append(False)
                    resets.append(i == 0)
                    regimes.append(r)
                    sessions.append(0)

        # Unrevealed query frames
        q_tags = list(rng.choice(FRAME_TAGS, size=queries_per_regime, replace=True))
        for tag in q_tags:
            v = mapping[int(tag)]
            d_len = int(rng.integers(delay_range[0], delay_range[1] + 1))
            dists = [int(rng.choice(DISTRACTORS)) for _ in range(d_len)]
            frame = [BYTE_LBRACK, int(tag)] + dists + [BYTE_Q, BYTE_RBRACK, BYTE_COLON, BYTE_SEMI]
            for i in range(len(frame) - 1):
                is_q = (frame[i] == BYTE_COLON)
                seq.append(frame[i])
                nxt.append(frame[i + 1])
                tgt.append(v if is_q else frame[i + 1])
                scored.append(is_q)
                in_sess.append(False)
                post_wipe.append(is_q)
                resets.append(i == 0)
                regimes.append(r)
                sessions.append(1)

    return ByteStreamEpisode(
        bytes_seq=np.asarray(seq, dtype=np.int32),
        next_bytes=np.asarray(nxt, dtype=np.int32),
        target_bytes=np.asarray(tgt, dtype=np.int32),
        scored_mask=np.asarray(scored, dtype=bool),
        in_session_mask=np.asarray(in_sess, dtype=bool),
        post_wipe_mask=np.asarray(post_wipe, dtype=bool),
        reset_mask=np.asarray(resets, dtype=bool),
        regime_id=np.asarray(regimes, dtype=np.int32),
        session_id=np.asarray(sessions, dtype=np.int32),
    )


def generate_byte_icl_batch(
    batch_size: int,
    rng: np.random.Generator,
    exposure_passes: int = 2,
    queries_per_seq: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate supervised 256-byte ICL training batch matching Session 0 of Habitat A.

    Returns:
        x: [B, T] int32 input byte sequence
        y: [B, T] int32 target byte sequence (actual next byte on context, mapping[K] on queries)
        q_mask: [B, T] float32 (1.0 at '?' query ':' positions, 0.0 elsewhere)
    """
    seq_len = exposure_passes * len(KEYS) * 5 + queries_per_seq * 3
    x = np.zeros((batch_size, seq_len), dtype=np.int32)
    y = np.zeros((batch_size, seq_len), dtype=np.int32)
    q_mask = np.zeros((batch_size, seq_len), dtype=np.float32)

    for b in range(batch_size):
        mapping = _sample_fresh_mapping(rng, KEYS, None)
        idx = 0
        for _ in range(exposure_passes):
            order = list(KEYS)
            rng.shuffle(order)
            for k in order:
                v = mapping[k]
                pkt = [BYTE_EQ, k, BYTE_COLON, v, BYTE_SEMI]
                for i in range(4):
                    x[b, idx] = pkt[i]
                    y[b, idx] = pkt[i + 1]
                    idx += 1
                x[b, idx] = BYTE_SEMI
                y[b, idx] = BYTE_EQ
                idx += 1
        q_keys = rng.choice(KEYS, size=queries_per_seq, replace=False)
        for k in q_keys:
            v = mapping[int(k)]
            pkt = [BYTE_Q, int(k), BYTE_COLON, BYTE_SEMI]
            for i in range(3):
                x[b, idx] = pkt[i]
                if i == 2:
                    y[b, idx] = v
                    q_mask[b, idx] = 1.0
                else:
                    y[b, idx] = pkt[i + 1]
                idx += 1
    return x, y, q_mask
