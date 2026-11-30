# Landslide4Sense splits

`l4s_splits.json` gives patch indices into `l4s_patches_v3.npy` / `l4s_masks_v3.npy` (4,839 usable patches,
stored in the order train, validation, test of the official competition partition; five patches with empty annotation removed).

- `train` / `val` / `test`: random 70/15/15 split, `np.random.RandomState(42).permutation(4839)`, sizes 3,387 / 725 / 727.
- `official`: competition partition, 3,794 / 245 / 800.

Only training (head initialisation, sampling, augmentation) depends on the run seed; the split is fixed.

The arrays are built from the public Landslide4Sense data by `data_prep/rebuild_l4s_patches_fixed.py`.
