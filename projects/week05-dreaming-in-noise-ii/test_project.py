"""Public tests for week 5. Run: uv run pytest projects/week05-dreaming-in-noise-ii"""

import math

import torch
from torch import nn

from atelier.nbimport import load_exports, project_notebook

nb = load_exports(project_notebook(__file__))

# The lectures' running schedule, written out so a test of one function never depends on
# another. Code index t = 0..3 is the paper's t = 1..4.
BETAS = torch.tensor([0.1, 0.2, 0.5, 0.5])
ABAR = torch.tensor([0.9, 0.72, 0.36, 0.18])  # cumulative product of 1 - BETAS
# The posterior variance beta_tilde_t = beta_t (1 - abar_{t-1}) / (1 - abar_t), abar_{-1} = 1.
POSTERIOR_VARIANCE = torch.tensor([0.0, 0.02 / 0.28, 0.14 / 0.64, 0.32 / 0.82])

# The inpainting tests' known image and mask: rows 0-1 known, rows 2-3 lost.
X_KNOWN = torch.linspace(-1, 1, 32).reshape(2, 1, 4, 4)  # (B, 1, S, S)
KEEP = torch.zeros(1, 1, 4, 4)
KEEP[..., :2, :] = 1


class ZeroModel(nn.Module):
    """Predicts zero noise for any input shape."""

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)


class ScaleModel(nn.Module):
    """Predicts a tenth of its input as the noise: cheap, and different at every step."""

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return 0.1 * x


class FlipModel(nn.Module):
    """Mixes each pixel with its mirror row, so the lost rows see the known ones."""

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return 0.1 * x + 0.2 * x.flip(-2)


def reference_step(
    x: torch.Tensor, t: int, eps: torch.Tensor, noise: torch.Tensor, clip_x0: bool = True
) -> torch.Tensor:
    """One reverse step on the deck schedule, from the literal numbers above."""
    abar = ABAR[t].item()
    abar_prev = ABAR[t - 1].item() if t > 0 else 1.0
    beta = BETAS[t].item()
    x0_hat = (x - math.sqrt(1 - abar) * eps) / math.sqrt(abar)
    if clip_x0:
        x0_hat = x0_hat.clamp(-1, 1)
    mean = (math.sqrt(abar_prev) * beta / (1 - abar)) * x0_hat + (
        math.sqrt(1 - beta) * (1 - abar_prev) / (1 - abar)
    ) * x
    return mean + math.sqrt(POSTERIOR_VARIANCE[t].item()) * noise


def reference_sample(
    model: nn.Module, shape: tuple[int, ...], generator: torch.Generator
) -> torch.Tensor:
    """DDPM's Algorithm 2 with the notebook's draw order: x_T, then per step eps, then noise."""
    x = torch.randn(shape, generator=generator)
    for t in (3, 2, 1, 0):
        eps = model(x, torch.full((shape[0],), t, dtype=torch.long))
        noise = torch.randn(shape, generator=generator) if t > 0 else torch.zeros(shape)
        x = reference_step(x, t, eps, noise)
    return x


def reference_inpaint(
    model: nn.Module,
    x_known: torch.Tensor,
    keep: torch.Tensor,
    generator: torch.Generator,
    resample: int,
) -> torch.Tensor:
    """RePaint on the deck schedule with the notebook's draw order (Part F, steps 1-6)."""
    shape = x_known.shape
    batch = shape[0]
    x = torch.randn(shape, generator=generator)
    for t in (3, 2, 1, 0):
        for r in range(resample if t > 0 else 1):
            eps = model(x, torch.full((batch,), t, dtype=torch.long))  # (1)
            noise = torch.randn(shape, generator=generator) if t > 0 else torch.zeros(shape)  # (2)
            unknown = reference_step(x, t, eps, noise)  # (3)
            if t > 0:  # (4) the known half, noised to the level x_{t-1} sits at
                abar_prev = ABAR[t - 1].item()
                fresh = torch.randn(shape, generator=generator)
                known = math.sqrt(abar_prev) * x_known + math.sqrt(1 - abar_prev) * fresh
            else:
                known = x_known
            x = keep * known + (1 - keep) * unknown  # (5)
            if r < resample - 1 and t > 0:  # (6) one forward step back up to level t
                beta = BETAS[t].item()
                fresh = torch.randn(shape, generator=generator)
                x = math.sqrt(1 - beta) * x + math.sqrt(beta) * fresh
    return x


def test_posterior_variance_on_deck_example() -> None:
    variance = nb.posterior_variance(BETAS)
    assert variance.shape == (4,)
    assert variance.dtype == torch.float32
    expected = torch.tensor([0.0, 0.071429, 0.21875, 0.390244])
    assert torch.allclose(variance, expected, atol=1e-5)


def test_p_sample_step_on_deck_example() -> None:
    x_t, eps_hat, noise = torch.tensor([1.6]), torch.tensor([0.5]), torch.tensor([-0.4])
    unclipped = nb.p_sample_step(x_t, 2, eps_hat, BETAS, noise, clip_x0=False)
    clipped = nb.p_sample_step(x_t, 2, eps_hat, BETAS, noise, clip_x0=True)
    assert unclipped.shape == (1,)
    assert math.isclose(unclipped.item(), 1.633717, abs_tol=1e-5)
    # x0_hat = 2 is clipped to 1 before it enters the mean.
    assert math.isclose(clipped.item(), 0.970805, abs_tol=1e-5)


def test_p_sample_step_adds_no_noise_at_t0() -> None:
    for clip_x0 in (False, True):
        for noise in (torch.tensor([0.0]), torch.tensor([-0.4]), torch.tensor([3.0])):
            x = nb.p_sample_step(torch.tensor([1.0]), 0, torch.tensor([0.5]), BETAS, noise, clip_x0)
            assert math.isclose(x.item(), 0.887426, abs_tol=1e-5)


def test_sample_matches_reference_draws() -> None:
    generator = torch.Generator().manual_seed(0)
    images = nb.sample(ScaleModel(), BETAS, (3, 1, 4, 4), generator)
    reference_generator = torch.Generator().manual_seed(0)
    expected = reference_sample(ScaleModel(), (3, 1, 4, 4), reference_generator)
    assert images.shape == (3, 1, 4, 4)
    assert torch.allclose(images, expected, atol=1e-5)
    # The generator was used exactly as Algorithm 2 uses it: no draw at t = 0.
    assert torch.equal(
        torch.randn(4, generator=generator), torch.randn(4, generator=reference_generator)
    )


def test_time_block_keeps_spatial_shape() -> None:
    torch.manual_seed(0)
    block = nb.TimeBlock(8, 16, time_dim=64)
    x = torch.randn(2, 8, 7, 7)  # (B, C, S, S)
    temb = torch.randn(2, 64)  # (B, E): the time_mlp output, already projected
    assert block(x, temb).shape == (2, 16, 7, 7)
    assert isinstance(block.time, nn.Linear)
    assert (block.time.in_features, block.time.out_features) == (64, 16)


def test_tiny_unet_shape_and_parameter_count() -> None:
    torch.manual_seed(0)
    model = nb.TinyUNet()
    for size in (16, 28):
        x = torch.randn(2, 1, size, size)
        assert model(x, torch.tensor([0, 999])).shape == (2, 1, size, size)
    assert sum(p.numel() for p in model.parameters()) == 147_681
    assert sum(p.numel() for p in nb.TinyUNet(base=32).parameters()) == 542_529


def test_inpaint_returns_known_pixels_exactly() -> None:
    restored = nb.inpaint(ScaleModel(), BETAS, X_KNOWN, KEEP, torch.Generator().manual_seed(0))
    assert restored.shape == X_KNOWN.shape
    assert torch.equal(restored[..., :2, :], X_KNOWN[..., :2, :])
    assert not torch.allclose(restored[..., 2:, :], X_KNOWN[..., 2:, :])


def test_inpaint_matches_reference_draws() -> None:
    # ScaleModel treats each pixel alone; FlipModel lets the known rows reach the lost ones.
    for model in (ScaleModel(), FlipModel()):
        for resample in (1, 2):
            where = f"{type(model).__name__}, resample={resample}"
            generator = torch.Generator().manual_seed(0)
            restored = nb.inpaint(model, BETAS, X_KNOWN, KEEP, generator, resample=resample)
            reference_generator = torch.Generator().manual_seed(0)
            expected = reference_inpaint(model, X_KNOWN, KEEP, reference_generator, resample)
            assert torch.allclose(restored, expected, atol=1e-5), where
            assert torch.equal(
                torch.randn(4, generator=generator), torch.randn(4, generator=reference_generator)
            ), f"{where}: a different number of draws"


def test_train_diffusion_returns_one_finite_loss_per_epoch() -> None:
    torch.manual_seed(0)
    model = nb.TinyUNet(base=8)  # GroupNorm(8, 8): one channel per group
    images = torch.randn(32, 1, 16, 16, generator=torch.Generator().manual_seed(1))
    seen: list[int] = []
    losses = nb.train_diffusion(
        model,
        images,
        ABAR,
        epochs=2,
        batch_size=16,
        lr=1e-3,
        generator=torch.Generator().manual_seed(0),
        on_epoch=seen.append,
    )
    assert len(losses) == 2
    assert all(isinstance(loss, float) and math.isfinite(loss) for loss in losses)
    assert seen == [1, 2]
