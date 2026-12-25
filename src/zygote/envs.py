"""Batched procedural continual-learning environments with shared 10D sensory I/O.

Both habitats present the exact same sensory and motor dimensions so a single
pluripotent Zygote DNA genome can develop into distinct circuits depending on
the habitat it experiences:

- Habitat A (`ForagingPoisonEnv`): volatile rapid-reversal foraging stream with
  periodic session resets that wipe transient firing/KV context while keeping
  the underlying rule intact for several sessions before secretly inverting.
- Habitat B (`DelayedRhythmEnv`): calm delayed-response working-memory stream
  (`cue -> delay_1 -> delay_2 -> query`) requiring sustained recurrent `H->H`
  activity across silent distractor steps.
"""

from __future__ import annotations

import numpy as np

N_CUES = 4
N_ACTIONS = 2
OBS_DIM = 6       # [cue_onehot(4), query_trigger(1), bias(1)]
SENSORY_DIM = 10  # [obs(6), prev_action_onehot(2), prev_r_pos(1), prev_r_neg(1)]


def _balanced_rules() -> np.ndarray:
    """All 6 balanced binary mappings R: {0,1,2,3} -> {0,1} (two 0s, two 1s)."""
    rules = []
    for i in range(N_CUES):
        for j in range(i + 1, N_CUES):
            r = np.zeros(N_CUES, dtype=np.int32)
            r[i] = 1
            r[j] = 1
            rules.append(r)
    return np.stack(rules, axis=0)  # [6, 4]


BALANCED_RULES = _balanced_rules()


def build_sensory_vector(
    obs: np.ndarray,
    prev_action: np.ndarray,
    prev_reward: np.ndarray,
    reset_mask: np.ndarray,
) -> np.ndarray:
    """Assemble [B, SENSORY_DIM] afferent input; zeros feedback where reset_mask is True."""
    batch = obs.shape[0]
    sensory = np.zeros((batch, SENSORY_DIM), dtype=np.float32)
    sensory[:, :OBS_DIM] = obs

    active = ~reset_mask.astype(bool)
    if np.any(active):
        idx = np.nonzero(active)[0]
        acts = prev_action[idx].astype(np.int32)
        sensory[idx, OBS_DIM + acts] = 1.0
        rew = prev_reward[idx].astype(np.float32)
        sensory[idx, OBS_DIM + 2] = np.maximum(rew, 0.0)
        sensory[idx, OBS_DIM + 3] = np.maximum(-rew, 0.0)
    return sensory


class ForagingPoisonEnv:
    """Habitat A: Volatile cue-to-action rule reversals with session resets.

    Every `session_len` steps, `reset_transient` fires: organisms and baselines
    must wipe transient firing states / KV caches and zero prev_action/reward
    afferents. The secret rule stays constant across multiple sessions before
    flipping every `reversal_interval` steps.
    """

    def __init__(
        self,
        batch_size: int,
        reversal_interval: int = 48,
        session_len: int = 12,
        cue_noise: float = 0.03,
        seed: int = 0,
        flip_mode: str = "invert",
    ) -> None:
        self.batch_size = int(batch_size)
        self.reversal_interval = int(reversal_interval)
        self.session_len = int(session_len)
        self.cue_noise = float(cue_noise)
        self.flip_mode = flip_mode
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.rule_idx = np.zeros(batch_size, dtype=np.int32)
        self.current_rule = np.zeros((batch_size, N_CUES), dtype=np.int32)
        self.current_cue = np.zeros(batch_size, dtype=np.int32)
        self.prev_action = np.zeros(batch_size, dtype=np.int32)
        self.prev_reward = np.zeros(batch_size, dtype=np.float32)
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        # All batch items share synchronized rule schedule when batch_size represents a population
        # so selection compares individuals fairly on identical difficulty; per-item random rule
        # diversity is still sampled across episodes/seeds.
        init_idx = int(self.rng.integers(0, len(BALANCED_RULES)))
        self.rule_idx[:] = init_idx
        self.current_rule[:] = BALANCED_RULES[init_idx]
        self.prev_action[:] = 0
        self.prev_reward[:] = 0.0
        obs, cue = self._sample_obs()
        self.current_cue = cue
        reset_mask = np.ones(self.batch_size, dtype=bool)
        sensory = build_sensory_vector(obs, self.prev_action, self.prev_reward, reset_mask)
        info = {
            "t": self.t,
            "cue": cue.copy(),
            "target": self.current_rule[np.arange(self.batch_size), cue].copy(),
            "scored": np.ones(self.batch_size, dtype=bool),
            "is_delay": np.zeros(self.batch_size, dtype=bool),
            "reset_transient": True,
            "is_reversal": False,
        }
        return sensory, info

    def _sample_obs(self) -> tuple[np.ndarray, np.ndarray]:
        # Sample one shared cue sequence for fair population ranking inside a generation
        cue_scalar = int(self.rng.integers(0, N_CUES))
        cue = np.full(self.batch_size, cue_scalar, dtype=np.int32)
        obs = np.zeros((self.batch_size, OBS_DIM), dtype=np.float32)
        obs[:, cue_scalar] = 1.0
        if self.cue_noise > 0.0:
            noise = self.rng.normal(0.0, self.cue_noise, size=(self.batch_size, N_CUES)).astype(np.float32)
            obs[:, :N_CUES] += noise
        obs[:, 4] = 1.0  # query_trigger
        obs[:, 5] = 1.0  # bias
        return obs, cue

    def _flip_rule(self) -> None:
        if self.flip_mode == "invert":
            self.current_rule = 1 - self.current_rule
        else:
            cur = int(self.rule_idx[0])
            candidates = [i for i in range(len(BALANCED_RULES)) if i != cur]
            nxt = int(self.rng.choice(candidates))
            self.rule_idx[:] = nxt
            self.current_rule[:] = BALANCED_RULES[nxt]

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        """Apply action for current step, advance to next step."""
        action = np.asarray(action, dtype=np.int32)
        targets = self.current_rule[np.arange(self.batch_size), self.current_cue]
        correct = (action == targets)
        reward = np.where(correct, 1.0, -1.0).astype(np.float32)

        self.prev_action = action.copy()
        self.prev_reward = reward.copy()
        self.t += 1

        is_reversal = (self.reversal_interval > 0) and (self.t % self.reversal_interval == 0)
        if is_reversal:
            self._flip_rule()

        reset_transient = (self.session_len > 0) and (self.t % self.session_len == 0)
        reset_mask = np.full(self.batch_size, reset_transient, dtype=bool)
        if reset_transient:
            self.prev_action[:] = 0
            self.prev_reward[:] = 0.0

        obs, cue = self._sample_obs()
        self.current_cue = cue
        sensory = build_sensory_vector(obs, self.prev_action, self.prev_reward, reset_mask)
        next_info = {
            "t": self.t,
            "cue": cue.copy(),
            "target": self.current_rule[np.arange(self.batch_size), cue].copy(),
            "scored": np.ones(self.batch_size, dtype=bool),
            "is_delay": np.zeros(self.batch_size, dtype=bool),
            "reset_transient": reset_transient,
            "is_reversal": is_reversal,
        }
        return sensory, reward, correct, next_info


class DelayedRhythmEnv:
    """Habitat B: Calm delayed working-memory trials (`cue -> delay_1 -> delay_2 -> query`).

    Trials are `trial_len = 4` steps long (default: 1 cue + 2 silent distractor
    delays + 1 query). At query time, cues {0,1} and {2,3} map to binary actions
    under a calm rule that inverts at most once every `reversal_interval` steps
    (e.g. step 200).
    """

    def __init__(
        self,
        batch_size: int,
        delay_steps: int = 2,
        reversal_interval: int = 200,
        cue_noise: float = 0.03,
        distractor_noise: float = 0.05,
        seed: int = 1,
    ) -> None:
        self.batch_size = int(batch_size)
        self.delay_steps = int(delay_steps)
        self.trial_len = self.delay_steps + 2  # cue + delays + query
        self.reversal_interval = int(reversal_interval)
        self.cue_noise = float(cue_noise)
        self.distractor_noise = float(distractor_noise)
        self.rng = np.random.default_rng(seed)
        self.t = 0
        self.phase = 0
        self.trial_cue = np.zeros(batch_size, dtype=np.int32)
        self.current_rule = np.zeros((batch_size, N_CUES), dtype=np.int32)
        self.prev_action = np.zeros(batch_size, dtype=np.int32)
        self.prev_reward = np.zeros(batch_size, dtype=np.float32)
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.phase = 0
        # Default calm rule: cues {0,1} -> 0, cues {2,3} -> 1
        base = np.array([0, 0, 1, 1], dtype=np.int32)
        if self.rng.random() < 0.5:
            base = 1 - base
        self.current_rule[:] = base
        self.prev_action[:] = 0
        self.prev_reward[:] = 0.0
        cue_scalar = int(self.rng.integers(0, N_CUES))
        self.trial_cue[:] = cue_scalar
        obs = self._build_phase_obs(phase=0, cue_scalar=cue_scalar)
        reset_mask = np.ones(self.batch_size, dtype=bool)
        sensory = build_sensory_vector(obs, self.prev_action, self.prev_reward, reset_mask)
        info = {
            "t": self.t,
            "phase": 0,
            "cue": self.trial_cue.copy(),
            "target": self.current_rule[np.arange(self.batch_size), self.trial_cue].copy(),
            "scored": np.zeros(self.batch_size, dtype=bool),
            "is_delay": np.ones(self.batch_size, dtype=bool),
            "reset_transient": True,
            "is_reversal": False,
        }
        return sensory, info

    def _build_phase_obs(self, phase: int, cue_scalar: int) -> np.ndarray:
        obs = np.zeros((self.batch_size, OBS_DIM), dtype=np.float32)
        if phase == 0:
            obs[:, cue_scalar] = 1.0
            if self.cue_noise > 0.0:
                obs[:, :N_CUES] += self.rng.normal(0.0, self.cue_noise, (self.batch_size, N_CUES)).astype(np.float32)
            obs[:, 4] = 0.0  # cue presentation, not query yet
        elif phase < self.trial_len - 1:
            if self.distractor_noise > 0.0:
                obs[:, :N_CUES] += self.rng.normal(0.0, self.distractor_noise, (self.batch_size, N_CUES)).astype(np.float32)
            obs[:, 4] = 0.0  # silent delay
        else:
            if self.distractor_noise > 0.0:
                obs[:, :N_CUES] += self.rng.normal(0.0, self.distractor_noise * 0.5, (self.batch_size, N_CUES)).astype(np.float32)
            obs[:, 4] = 1.0  # query trigger!
        obs[:, 5] = 1.0  # bias
        return obs

    def step(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        action = np.asarray(action, dtype=np.int32)
        is_query_now = (self.phase == self.trial_len - 1)
        targets = self.current_rule[np.arange(self.batch_size), self.trial_cue]
        if is_query_now:
            correct = (action == targets)
            reward = np.where(correct, 1.0, -1.0).astype(np.float32)
            self.prev_action = action.copy()
            self.prev_reward = reward.copy()
        else:
            correct = np.zeros(self.batch_size, dtype=bool)
            reward = np.zeros(self.batch_size, dtype=np.float32)
            # Keep previous query feedback silent during delay steps
            self.prev_action[:] = 0
            self.prev_reward[:] = 0.0

        self.t += 1
        self.phase = self.t % self.trial_len

        is_reversal = (self.reversal_interval > 0) and (self.t % self.reversal_interval == 0)
        if is_reversal:
            self.current_rule = 1 - self.current_rule

        reset_transient = (self.phase == 0)
        if reset_transient:
            cue_scalar = int(self.rng.integers(0, N_CUES))
            self.trial_cue[:] = cue_scalar
        else:
            cue_scalar = int(self.trial_cue[0])

        # Only show prev query reward at the query-to-next-cue boundary? No, wipe transient cleanly at trial start
        reset_mask = np.full(self.batch_size, reset_transient, dtype=bool)
        obs = self._build_phase_obs(self.phase, cue_scalar)
        sensory = build_sensory_vector(obs, self.prev_action, self.prev_reward, reset_mask)
        next_info = {
            "t": self.t,
            "phase": self.phase,
            "cue": self.trial_cue.copy(),
            "target": self.current_rule[np.arange(self.batch_size), self.trial_cue].copy(),
            "scored": np.full(self.batch_size, self.phase == self.trial_len - 1, dtype=bool),
            "is_delay": np.full(self.batch_size, self.phase < self.trial_len - 1, dtype=bool),
            "reset_transient": reset_transient,
            "is_reversal": is_reversal,
        }
        return sensory, reward, correct, next_info


def generate_icl_batch(
    batch_size: int,
    seq_len: int,
    reversal_interval: int,
    session_len: int,
    rng: np.random.Generator,
    cue_noise: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate supervised meta-training episodes for static baseline ICL models.

    Returns:
        x: [B, T, SENSORY_DIM] inputs (with feedback zeroed at session boundaries)
        y: [B, T] ground-truth optimal action labels
    """
    x = np.zeros((batch_size, seq_len, SENSORY_DIM), dtype=np.float32)
    y = np.zeros((batch_size, seq_len), dtype=np.int32)
    n_rules = len(BALANCED_RULES)
    for b in range(batch_size):
        rule = BALANCED_RULES[int(rng.integers(0, n_rules))].copy()
        prev_a = 0
        prev_r = 0.0
        for t in range(seq_len):
            if t > 0 and reversal_interval > 0 and t % reversal_interval == 0:
                rule = 1 - rule
            reset_now = (t == 0) or (session_len > 0 and t % session_len == 0)
            cue = int(rng.integers(0, N_CUES))
            target = int(rule[cue])
            x[b, t, cue] = 1.0
            if cue_noise > 0.0:
                x[b, t, :N_CUES] += rng.normal(0.0, cue_noise, size=N_CUES).astype(np.float32)
            x[b, t, 4] = 1.0
            x[b, t, 5] = 1.0
            if not reset_now:
                x[b, t, OBS_DIM + prev_a] = 1.0
                x[b, t, OBS_DIM + 2] = max(prev_r, 0.0)
                x[b, t, OBS_DIM + 3] = max(-prev_r, 0.0)
            y[b, t] = target
            # Exploratory policy during ICL meta-training (mix of random + noisy oracle)
            # so baselines learn from both +1 and -1 reward feedback!
            if rng.random() < 0.5:
                act = int(rng.integers(0, N_ACTIONS))
            else:
                act = target
            prev_a = act
            prev_r = 1.0 if act == target else -1.0
    return x, y
