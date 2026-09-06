"""Visualize why dropout leaks on feature maps and DropBlock does not.

Builds a smooth, spatially correlated feature map, applies both masks at the
same drop rate, and measures how well a 3x3 average (a stand-in for the next
conv layer) can still reconstruct the dropped locations from neighbours.
"""

import numpy as np

from dropblock import apply, dropblock_mask, dropout_mask

FEAT_SIZE = 24
DROP_RATE = 0.15
BLOCK_SIZE = 5


def correlated_features(size: int, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(size=(size, size))
    smooth = np.copy(noise)
    for _ in range(6):  # repeated 3x3 smoothing -> strong local correlation
        smooth = local_mean(smooth)
    return smooth


def local_mean(x: np.ndarray) -> np.ndarray:
    padded = np.pad(x, 1, mode="edge")
    return sum(
        padded[1 + di:1 + di + x.shape[0], 1 + dj:1 + dj + x.shape[1]]
        for di in (-1, 0, 1) for dj in (-1, 0, 1)
    ) / 9.0


def leakage(features: np.ndarray, mask: np.ndarray) -> float:
    """Correlation between true values at dropped pixels and the next
    layer's neighbourhood average — high correlation = information leaked."""
    dropped = mask == 0
    if dropped.sum() < 2:
        return float("nan")
    neighbourhood = local_mean(apply(features, mask))
    return float(np.corrcoef(features[dropped], neighbourhood[dropped])[0, 1])


def main() -> None:
    rng = np.random.default_rng(0)
    features = correlated_features(FEAT_SIZE, rng)

    plain = dropout_mask(FEAT_SIZE, DROP_RATE, rng)
    block = dropblock_mask(FEAT_SIZE, DROP_RATE, BLOCK_SIZE, rng)

    print(f"feature map {FEAT_SIZE}x{FEAT_SIZE}, drop rate {DROP_RATE}, "
          f"block size {BLOCK_SIZE}")
    print(f"dropout   dropped {int((plain == 0).sum()):3d} px, "
          f"leakage corr = {leakage(features, plain):.3f}")
    print(f"dropblock dropped {int((block == 0).sum()):3d} px, "
          f"leakage corr = {leakage(features, block):.3f}")
    print("\nlower leakage means the next layer truly lost that region —")
    print("contiguous blocks remove information; scattered pixels do not.")

    for name, mask in [("dropout", plain), ("dropblock", block)]:
        print(f"\n{name} mask (X = dropped):")
        for row in mask[:12]:
            print("".join("X" if v == 0 else "." for v in row[:36]))


if __name__ == "__main__":
    main()
