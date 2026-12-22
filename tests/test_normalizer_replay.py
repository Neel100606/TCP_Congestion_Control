"""Tests for the observation normaliser and replay buffer (M2.2)."""

import numpy as np
import pytest

from agents.normalizer import RunningNormalizer
from agents.replay import ReplayBuffer


def test_running_mean_and_std_match_numpy():
    rng = np.random.default_rng(0)
    data = rng.normal(loc=[1.0, -5.0, 100.0], scale=[2.0, 0.5, 30.0], size=(5000, 3))
    norm = RunningNormalizer(3)
    for row in data:
        norm.update(row)
    assert np.allclose(norm.mean, data.mean(axis=0), rtol=1e-9, atol=1e-9)
    assert np.allclose(norm.std, data.std(axis=0, ddof=1), rtol=1e-9)


def test_normalised_data_has_about_zero_mean_and_unit_std():
    rng = np.random.default_rng(1)
    data = rng.normal(loc=50.0, scale=10.0, size=(4000, 2))
    norm = RunningNormalizer(2)
    for row in data:
        norm.update(row)
    z = np.array([norm.normalize(row) for row in data])
    assert np.allclose(z.mean(axis=0), 0.0, atol=0.05)
    assert np.allclose(z.std(axis=0), 1.0, atol=0.05)


def test_normalised_values_are_clipped():
    norm = RunningNormalizer(1, clip=10.0)
    for v in [0.0, 1.0, 0.0, 1.0]:
        norm.update([v])
    assert norm.normalize([1e6])[0] == pytest.approx(10.0)
    assert norm.normalize([-1e6])[0] == pytest.approx(-10.0)


def test_normalize_does_not_change_the_statistics():
    norm = RunningNormalizer(1)
    for v in [1.0, 2.0, 3.0]:
        norm.update([v])
    before = (norm.count, norm.mean.copy())
    norm.normalize([5.0])
    assert norm.count == before[0]
    assert np.allclose(norm.mean, before[1])


def test_state_dict_round_trip_gives_the_same_output():
    rng = np.random.default_rng(2)
    a = RunningNormalizer(4)
    for row in rng.normal(size=(100, 4)):
        a.update(row)
    b = RunningNormalizer(4)
    b.load_state_dict(a.state_dict())
    x = rng.normal(size=4)
    assert np.allclose(a.normalize(x), b.normalize(x))


def test_buffer_size_grows_then_stays_at_capacity():
    buf = ReplayBuffer(capacity=3, obs_size=2)
    for i in range(5):
        buf.add([i, i], action=0, reward=float(i), next_obs=[i, i], done=False)
    assert len(buf) == 3


def test_oldest_transitions_are_overwritten_first():
    buf = ReplayBuffer(capacity=3, obs_size=1, seed=0)
    for i in range(5):
        buf.add([float(i)], action=0, reward=float(i), next_obs=[0.0], done=False)
    # Rewards 0 and 1 were overwritten by 3 and 4; 2 survives.
    assert sorted(buf.rewards.tolist()) == [2.0, 3.0, 4.0]


def test_sample_shapes_and_values_come_from_the_buffer():
    buf = ReplayBuffer(capacity=10, obs_size=2, seed=0)
    for i in range(10):
        buf.add([i, -i], action=i % 3, reward=float(i), next_obs=[i + 1, 0],
                done=(i == 9))
    batch = buf.sample(32)
    assert batch["obs"].shape == (32, 2)
    assert batch["actions"].shape == (32,)
    assert set(batch["rewards"].tolist()) <= set(float(i) for i in range(10))
    # Each sampled obs and its reward must belong to the same stored transition.
    for o, r in zip(batch["obs"], batch["rewards"]):
        assert o[0] == r


def test_sampling_an_empty_buffer_is_an_error():
    with pytest.raises(ValueError):
        ReplayBuffer(capacity=4, obs_size=1).sample(2)
