# DropBlock vs. Dropout

A from-scratch NumPy demonstration of why plain dropout barely regularizes
convolutional feature maps, and why DropBlock — dropping contiguous
`block_size × block_size` regions instead of independent pixels — actually
removes information.

## Why

Activations in a conv feature map are strongly correlated with their neighbours,
so when dropout zeroes a single pixel, the next layer's receptive field
reconstructs it almost perfectly from the surrounding pixels — the "dropped"
information still propagates. DropBlock samples seed pixels from a Bernoulli
distribution (with rate `gamma` corrected so the overall dropped fraction matches
the target `drop_rate`) and expands each seed into a zeroed block, deleting whole
semantic regions. The paper reports +1.33% ImageNet accuracy over dropout (+1.55%
with label smoothing).

This demo makes the leak measurable: it builds a spatially correlated feature map,
applies both masks at the same drop rate, and computes the correlation between the
true values at dropped locations and what a 3×3 neighbourhood average (a stand-in
for the next conv layer) can still see there.

## Sample output

```
dropout   dropped  90 px, leakage corr = 0.986
dropblock dropped 174 px, leakage corr = 0.586
```

Dropout's dropped pixels are ~99% recoverable from their neighbours; DropBlock's
are not. The printed ASCII masks show the scattered-pixels vs. contiguous-blocks
difference at a glance.

## Code map

| File | Responsibility |
| --- | --- |
| `dropblock.py` | `gamma()` seed-rate correction, `dropblock_mask()`, `dropout_mask()`, and train-time rescaled `apply()` |
| `compare.py` | Correlated feature-map generator, leakage metric, side-by-side comparison and mask visualization |

## Run

```bash
pip install -r requirements.txt
python compare.py
```

Tune `DROP_RATE`, `BLOCK_SIZE`, and `FEAT_SIZE` at the top of `compare.py`.
For training real CNNs, use the production implementations:
[`torchvision.ops.DropBlock2d`](https://docs.pytorch.org/vision/master/generated/torchvision.ops.DropBlock2d.html)
or [miguelvr/dropblock](https://github.com/miguelvr/dropblock).
