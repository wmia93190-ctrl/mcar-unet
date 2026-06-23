import numpy as np
import torch

from mcar_unet.model import UNet
from mcar_unet.postprocessing import (
    anatomy_constrained_postprocess,
    compute_mcar,
    compute_section_mcar,
)
from mcar_unet.preprocessing import make_dual_channel


def test_model_output_shape():
    model = UNet()
    output = model(torch.zeros(1, 2, 64, 64))
    assert output.shape == (1, 3, 64, 64)


def test_dual_channel_is_finite():
    image = np.linspace(0, 1000, 64 * 64, dtype=np.float32).reshape(64, 64)
    channels = make_dual_channel(image)
    assert channels.shape == (2, 64, 64)
    assert np.isfinite(channels).all()


def test_postprocessing_and_mcar():
    image = np.ones((32, 32), dtype=np.float32)
    prediction = np.zeros((32, 32), dtype=np.uint8)
    prediction[:, 5:8] = 2
    prediction[:, 24:27] = 2
    prediction[8:24, 10:22] = 1
    cleaned = anatomy_constrained_postprocess(prediction, image)
    assert np.count_nonzero(cleaned == 1) > 0
    assert np.count_nonzero(cleaned == 2) > 0
    assert np.isfinite(compute_mcar(cleaned))
    assert len(compute_section_mcar(cleaned)) == 4
