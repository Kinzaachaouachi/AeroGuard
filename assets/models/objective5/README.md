# Objective 5 runtime model assets

Place the exported image and sensor inference artifacts under:

- `imgmoteurs/` — image configuration, validation scores, and the
  `ConvNeXtTiny.keras` / `EfficientNetB0.keras` classifiers.
- `texte/` — sensor preprocessing configuration, validation scores, and the
  saved ensemble model files.

The original `unet_segmentation.keras` is not loaded by the current inference
pipeline; image localization uses the classifier CAMs and saliency code.
Training notebooks, archives, and evaluation reports are not runtime assets.
