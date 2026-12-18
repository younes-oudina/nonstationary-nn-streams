import pytest
import torch

from softresets.models import build_model
from softresets.optim import build_method


@pytest.mark.parametrize("scale", [0.1, 0.05])
def test_lecun_draw(scale):
    cfg = "configs/random_label_mnist.yaml"
    model = build_model(cfg, seed=3)
    method = build_method("soft-reset", cfg, model, 3, prior_sampler="lecun", p=scale)
    state = method.generator.get_state()
    method.sample_prior_noise()
    first = method.noise.clone()
    for chunk, param in zip(method.noise_chunks, model.parameters(), strict=True):
        if param.ndim == 1:
            assert chunk.count_nonzero() == 0
        else:
            sigma = scale / param.shape[1] ** 0.5
            assert chunk.abs().max() <= 2 * sigma / 0.87962566103423978
            assert chunk.std().item() == pytest.approx(sigma, rel=0.06)
    method.sample_prior_noise()
    assert not torch.equal(method.noise, first)
    method.generator.set_state(state)
    method.sample_prior_noise()
    assert torch.equal(method.noise, first)
