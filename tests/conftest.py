import numpy as np
import pytest
from PIL import Image


@pytest.fixture
def synthetic_image() -> Image.Image:
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 255, size=(300, 400, 3), dtype=np.uint8)
    return Image.fromarray(pixels)
