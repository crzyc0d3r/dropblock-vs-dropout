"""DropBlock: structured dropout for convolutional feature maps.

Plain dropout zeroes independent pixels, but neighbouring activations in a
conv feature map are highly correlated, so the dropped pixel's information
still leaks through its neighbours. DropBlock instead samples seed pixels
from a Bernoulli distribution and zeroes an entire block_size x block_size
region around each seed, removing whole semantic regions and forcing the
network to use more distributed evidence.

Reference implementation in NumPy; see the paper's reported ImageNet gains
(+1.33% over dropout, +1.55% with label smoothing) and the PyTorch versions
in torchvision (DropBlock2d) and https://github.com/miguelvr/dropblock.
"""

import numpy as np


def gamma(drop_rate: float, block_size: int, feat_size: int) -> float:
    """Seed probability that yields ~drop_rate dropped activations overall."""
    return (
        drop_rate / (block_size ** 2)
        * feat_size ** 2 / (feat_size - block_size + 1) ** 2
    )


def dropblock_mask(feat_size: int, drop_rate: float, block_size: int,
                   rng: np.random.Generator) -> np.ndarray:
    """Return a binary keep-mask (1 = keep) for one 2-D feature map."""
    seed_region = feat_size - block_size + 1
    seeds = rng.random((seed_region, seed_region)) < gamma(
        drop_rate, block_size, feat_size
    )

    mask = np.ones((feat_size, feat_size))
    for i, j in zip(*np.nonzero(seeds)):
        mask[i:i + block_size, j:j + block_size] = 0.0
    return mask


def dropout_mask(feat_size: int, drop_rate: float,
                 rng: np.random.Generator) -> np.ndarray:
    """Plain dropout keep-mask for comparison."""
    return (rng.random((feat_size, feat_size)) >= drop_rate).astype(float)


def apply(features: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Apply a keep-mask with the usual train-time rescaling."""
    keep_fraction = mask.mean()
    return features * mask / max(keep_fraction, 1e-8)
