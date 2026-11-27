# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import pytest
import torch

from .omni_fmri import OmniFmri, OmniFmriModel

_TINY = dict(img_size=16, n_frames=4, embed_dim=16, depth=2, num_heads=2)


def _volumes(batch_size: int, shape=(14, 18, 14), n_times: int = 4) -> torch.Tensor:
    """Brain-like volumes: a noisy ball on a zero background."""
    torch.manual_seed(0)
    axes = [torch.linspace(-1, 1, s) for s in shape]
    ball = sum(g**2 for g in torch.meshgrid(*axes, indexing="ij")) < 0.8
    noise = torch.randn(batch_size, *shape, n_times)
    return torch.where(ball[None, ..., None], 100 + noise, 0.0)


@pytest.mark.parametrize("n_outputs", [None, 3])
@pytest.mark.parametrize("pooling", ["cls", "mean"])
@pytest.mark.parametrize("n_times", [2, 4, 6])
def test_output_shape(n_outputs: int | None, pooling: str, n_times: int) -> None:
    model = OmniFmri(**_TINY, pooling=pooling).build(n_times, n_outputs=n_outputs)
    assert isinstance(model, OmniFmriModel)
    out = model(_volumes(2, n_times=n_times))
    assert out.shape == (2, n_outputs or _TINY["embed_dim"])
    assert out.isfinite().all()


def test_batch_padding_does_not_leak() -> None:
    """Samples with different token counts give the same output alone or batched."""
    model = OmniFmri(**_TINY).build(4).eval()
    x = _volumes(2)
    x[1, :7] = 0  # fewer foreground patches, so a shorter sequence
    with torch.no_grad():
        _, valid = model.forward_tokens(x)
        assert valid[0].sum() != valid[1].sum()
        batched = model(x)
        single = torch.cat([model(x[:1]), model(x[1:])])
    torch.testing.assert_close(batched, single, atol=1e-5, rtol=1e-5)


def test_background_is_not_tokenized() -> None:
    model = OmniFmri(**_TINY).build(4)
    _, valid = model.forward_tokens(torch.zeros(1, 16, 16, 16, 4))
    assert valid.sum() == 1  # CLS only


def test_rejects_surface_data() -> None:
    model = OmniFmri(**_TINY).build(4)
    with pytest.raises(ValueError, match="volumetric"):
        model(torch.randn(2, 100, 4))


def test_rejects_bad_thresholds() -> None:
    with pytest.raises(ValueError, match="thresholds"):
        OmniFmri(**_TINY, thresholds=[0.1, 0.2])


def test_loads_original_checkpoint_layout(tmp_path) -> None:
    """Weights saved in the original AdaptiveMAE layout load into the port."""
    source = OmniFmri(**_TINY).build(4)
    state = {}
    for key, value in source.state_dict().items():
        if key.startswith(("patch_attn.", "zero_conv.")):
            state[f"encoder.mixed_patch.{key}"] = value
        else:
            state[f"encoder.{key}"] = value
    state["encoder.mixed_patch.cls_token"] = state["encoder.cls_token"]
    state["encoder.mixed_patch.base_pos_embed"] = state["encoder.pos_embed"]
    state["encoder.patch_tokenizer.mean"] = torch.zeros(1)
    state["decoder.decoder_embed.weight"] = torch.zeros(1)
    path = tmp_path / "checkpoint.pth"
    torch.save({"model_state_dict": state, "config": {}}, path)

    loaded = OmniFmri(**_TINY, from_pretrained_name=str(path)).build(4, n_outputs=2)
    x = _volumes(1)
    with torch.no_grad():
        torch.testing.assert_close(loaded.forward_tokens(x), source.forward_tokens(x))
