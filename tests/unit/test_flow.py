import numpy as np
import torch

from behavior_course.flow import fm


def test_scalar_hand_example_exact_with_true_velocity():
    a, eps = 2.0, -1.0
    assert fm.interpolate(a, eps, 0.25) == 0.25 * -1 + 0.75 * 2
    traj = fm.euler_sample(lambda x, t, c: fm.target_velocity(a, eps), eps, num_steps=4)
    assert np.isclose(traj[-1], a)  # straight path: Euler is exact


def test_time_distribution_range_and_mean():
    torch.manual_seed(0)
    t = fm.sample_time(100_000)
    assert t.min() >= 0.001 and t.max() <= 1.0
    assert abs(float(t.mean()) - (0.6 * 0.999 + 0.001)) < 0.005


def test_fm_learns_gaussian_shift():
    torch.manual_seed(0)
    model = fm.VelocityMLP(1, hidden=64)
    fm.train_fm(model, lambda n: (torch.randn(n, 1) * 0.1 + 3.0, None), lambda n: torch.randn(n, 1), steps=800, seed=0)
    x = fm.sample(model, torch.randn(2000, 1))
    assert abs(float(x.mean()) - 3.0) < 0.15 and float(x.std()) < 0.4


def test_shortcut_weaker_with_correlated_noise():
    ind = fm.shortcut_mse(0.9999, 0.5, correlated_noise=False)
    cor = fm.shortcut_mse(0.9999, 0.5, correlated_noise=True)
    assert ind["mse_shortcut"] < 0.1 * ind["mse_zero"]          # cheat works with white noise
    assert cor["mse_shortcut"] > 10 * ind["mse_shortcut"]          # and much worse with matched noise


def test_grad_variance_decreases_with_K():
    torch.manual_seed(0)
    model = fm.VelocityMLP(4, cond_dim=2, hidden=32)
    a, c = torch.randn(32, 4), torch.randn(32, 2)
    nf = lambda n: torch.randn(n, 4)  # noqa: E731
    v1 = fm.grad_variance(model, a, c, 1, nf, reps=20)
    v8 = fm.grad_variance(model, a, c, 8, nf, reps=20)
    assert v8 < 0.4 * v1
