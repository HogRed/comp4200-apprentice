"""Public tests for week 4. Run: uv run pytest projects/week04-dreaming-in-noise-i"""

import math

import pytest
import torch
import torch.nn.functional as F

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# The lectures' running schedule, written out so a test of one function never depends on
# another. Code index t = 0..3 is the paper's t = 1..4.
BETAS = torch.tensor([0.1, 0.2, 0.5, 0.5])
ABAR = torch.tensor([0.9, 0.72, 0.36, 0.18])  # cumulative product of 1 - BETAS


def test_linear_betas_match_ddpm_endpoints() -> None:
    betas = nb.linear_betas(1000)
    assert betas.shape == (1000,)
    assert betas.dtype == torch.float32
    assert math.isclose(betas[0].item(), 1e-4, rel_tol=1e-5)
    assert math.isclose(betas[-1].item(), 0.02, rel_tol=1e-5)


def test_alpha_bars_on_deck_example() -> None:
    alpha_bar = nb.alpha_bars(BETAS)
    assert alpha_bar.shape == (4,)
    assert alpha_bar.dtype == torch.float32
    assert torch.allclose(alpha_bar, ABAR, atol=1e-6)


def test_cosine_betas_on_deck_example() -> None:
    betas = nb.cosine_betas(4, s=0.0)
    assert betas.shape == (4,)
    assert betas.dtype == torch.float32
    # The last step would be 1 (alpha_bar reaches 0); it is clipped at max_beta = 0.999.
    expected = torch.tensor([0.146447, 0.414214, 0.707107, 0.999])
    assert torch.allclose(betas, expected, atol=1e-5)


def test_q_sample_on_deck_example() -> None:
    x0 = torch.tensor([[2.0], [-1.0]])  # (B, D) with D = 1
    t = torch.tensor([2, 0])
    noise = torch.tensor([[0.5], [-1.0]])
    x_t = nb.q_sample(x0, t, noise, ABAR)
    assert x_t.shape == (2, 1)
    assert torch.allclose(x_t, torch.tensor([[1.6], [-1.264911]]), atol=1e-5)


def test_q_sample_keeps_image_shape() -> None:
    # Week 5 sends images (B, 1, S, S) through the same function.
    x0 = torch.randn(3, 1, 4, 4, generator=torch.Generator().manual_seed(1851))
    t = torch.tensor([0, 1, 3])
    x_t = nb.q_sample(x0, t, torch.zeros_like(x0), ABAR)
    assert x_t.shape == x0.shape
    assert torch.allclose(x_t[0], math.sqrt(0.9) * x0[0], atol=1e-6)


def test_timestep_embedding_on_deck_example() -> None:
    emb = nb.timestep_embedding(torch.tensor([1, 2]), 4)
    expected = torch.tensor(
        [
            [0.841471, 0.010000, 0.540302, 0.999950],  # t = 1: [sin | cos], frequencies 1, 0.01
            [0.909297, 0.019999, -0.416147, 0.999800],  # t = 2
        ]
    )
    assert emb.shape == (2, 4)
    assert emb.dtype == torch.float32
    assert torch.allclose(emb, expected, atol=1e-5)


def test_timestep_embedding_rejects_odd_dim() -> None:
    with pytest.raises(ValueError):
        nb.timestep_embedding(torch.tensor([1, 2]), 5)


def test_noise_predictor_shape_and_parameter_count() -> None:
    model = nb.NoisePredictor()
    x = torch.randn(5, 2)  # (B, D)
    t = torch.tensor([0, 1, 10, 500, 999])
    assert model(x, t).shape == (5, 2)
    assert sum(p.numel() for p in model.parameters()) == 45_698
    # Linear, ReLU, then two (Linear, ReLU) pairs, then the output Linear.
    assert len(model.net) == 7


def test_diffusion_loss_matches_reference_draws() -> None:
    torch.manual_seed(0)
    model = nb.NoisePredictor()
    x0 = nb.hairspring(64, torch.Generator().manual_seed(1851))  # (B, D)
    loss = nb.diffusion_loss(model, x0, ABAR, torch.Generator().manual_seed(3))

    # The same draws, in the same order: one step per row first, then the noise.
    g = torch.Generator().manual_seed(3)
    t = torch.randint(0, 4, (64,), generator=g)
    noise = torch.randn(x0.shape, generator=g)
    abar = ABAR[t][:, None]  # (B, 1)
    x_t = abar.sqrt() * x0 + (1 - abar).sqrt() * noise
    with torch.no_grad():
        expected = F.mse_loss(model(x_t, t), noise)
    assert loss.dim() == 0
    assert abs(loss.item() - expected.item()) < 1e-6


def test_predict_x0_on_deck_example() -> None:
    x0_hat = nb.predict_x0(torch.tensor([[1.6]]), torch.tensor([2]), torch.tensor([[0.3]]), ABAR)
    assert x0_hat.shape == (1, 1)
    assert math.isclose(x0_hat.item(), 2.266667, abs_tol=1e-5)


def test_train_noise_predictor_returns_one_finite_loss_per_step() -> None:
    torch.manual_seed(0)
    model = nb.NoisePredictor()
    data = nb.hairspring(256, torch.Generator().manual_seed(1851))
    seen: list[int] = []
    losses = nb.train_noise_predictor(
        model,
        data,
        ABAR,
        steps=20,
        batch_size=32,
        lr=1e-3,
        generator=torch.Generator().manual_seed(0),
        on_step=seen.append,
    )
    assert len(losses) == 20
    assert all(isinstance(loss, float) and math.isfinite(loss) for loss in losses)
    assert seen == list(range(1, 21))
