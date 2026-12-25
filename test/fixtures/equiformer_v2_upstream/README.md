# EquiformerV2 upstream fixture (MIT)

Vendored from https://github.com/atomicarchitects/equiformer_v2 for offline numerical
parity tests of Enerzyme's EquiformerV2 Core / SO(2) attention blocks.

- Pin: see `COMMIT_SHA` (main at vendor time)
- Source tree: `nets/equiformer_v2/`
- Local adaptations include renaming `so3.py` to `eqv2_so3.py`, adjusting
  local imports for isolated loading and loading the pinned `Jd.pt` on CPU
  in `wigner.py`. Preserve these changes when refreshing the fixture.

Run `python -m scripts.audits.check_equiformer_v2_grid` from the source
root to check the sampled activation and its input gradient. The optional
ethanol control uses the two upstream blocks with Enerzyme's differentiable
rotation matrices, embedding and energy readout. The original OC20 force
head is outside the scope of this test.

Do **not** use this fixture as a production dependency. Refresh:

```bash
SHA=$(cat COMMIT_SHA)  # or update to a new commit
for f in activation.py drop.py input_block.py layer_norm.py radial_function.py so2_ops.py transformer_block.py so3.py wigner.py edge_rot_mat.py; do
  curl -sL -o "$f" "https://raw.githubusercontent.com/atomicarchitects/equiformer_v2/${SHA}/nets/equiformer_v2/$f"
done
```
