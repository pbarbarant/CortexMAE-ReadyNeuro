"""Visual check of the positions on the MNI mask: mm vs Laplacian, before and after RoPE."""

# %%
import matplotlib.pyplot as plt
import numpy as np
import torch
from nibabel import Nifti1Image
from nilearn import datasets, plotting

from fmrifm.config import parse_config
from fmrifm.position import RoPEnD
from fmrifm.pretrain_data import (
    build_patch_grid,
    laplacian_patch_coordinates,
    world_coordinates,
)

config = parse_config(["--config", "configs/model.yaml"]).model
patch_size = config.patch_size  # 6x6x6 voxels of 2 mm = 12 mm
threshold = 0.1  # keep patches more than 10% cortical grey matter
mask_img = datasets.load_mni152_brain_mask(resolution=2)
mask = mask_img.get_fdata() > 0
cortex = (
    datasets.load_mni152_gm_template(resolution=2).get_fdata() > 0.5
) & mask
grid = build_patch_grid(cortex, patch_size, threshold)
print(
    "brain voxels",
    mask.sum(),
    "grey-matter voxels",
    cortex.sum(),
    "patches",
    len(grid),
)

# Before RoPE: the [N, 3] coordinates each patch is given.
mm = world_coordinates(grid.centers, mask_img.affine)
laplacian = laplacian_patch_coordinates(
    np.flatnonzero(mask),
    mask.shape,
    grid,
    mask_img.affine,
    patch_size,
    threshold,
    config.pos_laplacian_scale,
)

# After RoPE: the encoder's sin features (head 0, first direction, time token 0).
rope = RoPEnD(
    head_dim=config.dim // config.n_heads,
    n_heads=config.n_heads,
    min_wavelength=config.resolved_pos_min_wavelength,
    max_wavelength=config.pos_max_wavelength,
)
n_scales = len(rope.wavelengths)
scales = [0, n_scales // 2, n_scales - 1]


def rope_sin(coords):
    features = rope(torch.from_numpy(coords)[None], time_tokens=1)[0, 0, 0]
    return features[:, : rope.head_dim].numpy()[:, [2 * s for s in scales]]


def paint(values):
    volume = np.zeros(mask.shape, np.float32)
    for (i, j, k), value in zip(
        np.rint(grid.centers - (patch_size - 1) / 2).astype(int), values
    ):
        volume[i : i + patch_size, j : j + patch_size, k : k + patch_size] = (
            value
        )
    volume[~cortex] = 0
    return Nifti1Image(volume, mask_img.affine)


axes_names = ["left-right", "posterior-anterior", "inferior-superior"]
rows = [
    ("mm", mm, axes_names, np.abs(mm).max()),
    (
        f"Laplacian x {config.pos_laplacian_scale:g}",
        laplacian,
        axes_names,
        config.pos_laplacian_scale,
    ),
    (
        "RoPE(mm)",
        rope_sin(mm),
        [f"sin, wavelength {rope.wavelengths[s]:.0f}" for s in scales],
        1,
    ),
    (
        "RoPE(Laplacian)",
        rope_sin(laplacian),
        [f"sin, wavelength {rope.wavelengths[s]:.0f}" for s in scales],
        1,
    ),
]
fig, axes = plt.subplots(len(rows), 3, figsize=(24, 14))
for r, (label, values, names, vmax) in enumerate(rows):
    for c in range(3):
        plotting.plot_stat_map(
            paint(values[:, c]),
            cut_coords=(0, -18, 12),
            cmap="RdBu_r",
            vmax=vmax,
            bg_img=None,
            black_bg=False,
            draw_cross=False,
            axes=axes[r, c],
            title=f"{label}: {names[c]}",
        )
print("Laplacian min", laplacian.min(axis=0), "max", laplacian.max(axis=0))
