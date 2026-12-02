"""Shared components for the CPU reproduction labs. The fixture is synthetic."""
from dataclasses import dataclass

import numpy as np
import torch

from behavior_course.data.actions import (
    make_delta_chunks,
    normalize,
    per_timestamp_stats,
    unnormalize,
)
from behavior_course.flow import fm
from behavior_course.inpainting.correlated import (
    compress,
    correction_matrix,
    gripper_variation_high,
    sample_with_inpainting,
)
from behavior_course.math.cholesky import temporal_ar1_correlation
from behavior_course.robotics.r1pro import ACTION_DIM, ACTION_HORIZON, MODEL_ACTION_DIM, to_absolute
from behavior_course.system2.tracker import StageTracker


@dataclass(frozen=True)
class ChunkBatch:
    physical: np.ndarray
    state: np.ndarray
    task: np.ndarray
    episodes: np.ndarray
    normalized: np.ndarray
    mean: np.ndarray
    std: np.ndarray

    def decode(self, normalized, state):
        physical_delta = unnormalize(normalized[..., :ACTION_DIM], self.mean, self.std)
        return to_absolute(physical_delta, state)


def make_batch(seed=41):
    """Construct independent episodes, fit statistics on training episodes only."""
    rng = np.random.default_rng(seed)
    physical, start, delta, task, episodes = [], [], [], [], []
    for episode in range(16):
        task_id = episode % 2
        direction = 2 * task_id - 1
        state = np.zeros((40, ACTION_DIM))
        state[:, 7] = rng.uniform(-0.2, 0.2) + direction * np.arange(40) * 0.007
        action = state.copy()
        action[:, 0] = 0.15
        action[:, 7] += direction * 0.007
        action[:, [14, 22]] = 1.0
        chunks = np.stack([action[i:i + ACTION_HORIZON] for i in range(len(state) - ACTION_HORIZON + 1)])
        physical.extend(chunks)
        start.extend(state[:len(chunks)])
        delta.extend(make_delta_chunks(state, action, ACTION_HORIZON))
        task.extend([task_id] * len(chunks))
        episodes.extend([episode] * len(chunks))

    delta, episodes = np.asarray(delta), np.asarray(episodes)
    mean, std = per_timestamp_stats(delta[episodes < 12])
    values = normalize(delta, mean, std)
    padded = np.pad(values, ((0, 0), (0, 0), (0, MODEL_ACTION_DIM - ACTION_DIM)))
    return ChunkBatch(np.asarray(physical), np.asarray(start), np.asarray(task), episodes, padded, mean, std)


def arm_covariance():
    return temporal_ar1_correlation(ACTION_HORIZON, 0.65)


def fit_toy_policy(batch, seed=42, steps=600):
    """Learn the moving arm coordinate with a task-conditioned velocity MLP."""
    torch.manual_seed(seed)
    training = batch.episodes < 12
    target = torch.as_tensor(batch.normalized[training, :, 7], dtype=torch.float32)
    context = torch.nn.functional.one_hot(torch.from_numpy(batch.task[training]), num_classes=2).float()
    model = fm.VelocityMLP(ACTION_HORIZON, cond_dim=2, hidden=48)
    generator = torch.Generator().manual_seed(seed)

    def draw(size):
        rows = torch.randint(len(target), (size,), generator=generator)
        return target[rows], context[rows]

    factor = torch.as_tensor(np.linalg.cholesky(arm_covariance()), dtype=torch.float32)
    losses = fm.train_fm(model, draw, lambda n: torch.randn(n, ACTION_HORIZON, generator=generator) @ factor.T,
                        steps=steps, batch=48, seed=seed, num_flow_samples=2)
    return model, losses


def policy_backend(model, batch, task, seed=43):
    """Adapt the CPU velocity model to the replay backend contract."""
    rng = np.random.default_rng(seed)
    factor = np.linalg.cholesky(arm_covariance())
    kept, free = np.arange(4), np.arange(4, ACTION_HORIZON)
    correction = correction_matrix(arm_covariance(), kept, free)
    context = torch.nn.functional.one_hot(torch.tensor([task]), num_classes=2).float()

    @torch.no_grad()
    def velocity(noisy_actions, time):
        inputs = torch.as_tensor(noisy_actions, dtype=torch.float32)
        return model(inputs, time, context).numpy()

    def infer(state, stage, prefix):
        noise = rng.standard_normal((1, ACTION_HORIZON)) @ factor.T
        fixed = None
        if prefix is not None:
            arm_delta = prefix[:, 7] - state[7]
            fixed = normalize(arm_delta, batch.mean[:4, 7], batch.std[:4, 7])[None, :]
        arm, _ = sample_with_inpainting(velocity, noise, fixed, kept, free, correction)
        model_chunk = np.zeros((ACTION_HORIZON, MODEL_ACTION_DIM))
        model_chunk[:, 7] = arm[0]
        logits = np.eye(15)[min(stage + 1, 14)]
        return batch.decode(model_chunk, state), logits

    return infer


def prepare_chunk(actions, compress_enabled=True):
    """Return executed commands and the next prefix in the uncompressed action space."""
    should_compress = compress_enabled and not gripper_variation_high(actions)
    consumed = 26 if should_compress else 20
    prefix = actions[consumed:consumed + 4].copy()
    commands = compress(actions) if should_compress else actions[:20].copy()
    return commands, prefix, should_compress


def replay(task, observations, infer, correct=None):
    """Replay observations with a replaceable policy backend and correction rule.

    The backend takes (observation, current_stage, previous_prefix). Corrections
    run before selecting the execution window. Stage votes affect the next call.
    """
    tracker = StageTracker(task)
    commands, cursor, prefix, trace, output = None, 0, None, [], []
    for tick, observation in enumerate(observations):
        if commands is None or cursor == len(commands):
            before = tracker.current_stage
            action, votes = infer(observation, before, prefix)
            if correct is not None:
                action = correct(observation, before, action)
            commands, prefix, compressed = prepare_chunk(action)
            cursor = 0
            after = tracker.update(votes)
            trace.append({"tick": tick, "stage_in": before, "stage_out": after, "compressed": compressed})
        output.append(commands[cursor])
        cursor += 1
    return np.stack(output), trace
