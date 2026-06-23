# Method scope and manuscript-to-code mapping

This repository starts after localization and physical-length calibration. Its input is a
pre-cropped, standardized 10-cm proximal femoral shaft ROI.

## Included

- Raw-intensity and CLAHE dual-channel preprocessing.
- Compact U-Net with two input channels and three output classes:
  background (0), medullary cavity (1), and cortical bone (2).
- 256 x 256 patch training.
- Rotation (up to +/-35 degrees), shear (up to +/-15 degrees), and one-sided gamma
  augmentation (0.6-1.6).
- Source-code training constraints for medullary Dice, inner containment, outside-cortex
  suppression, and bilateral cortex consistency.
- Gaussian-weighted sliding-window inference.
- Intensity/area-weighted cortical component selection with weights 0.6/0.4.
- Topological medullary containment, largest-component retention, and hole filling.
- MCAR calculation as medullary pixel area divided by cortical pixel area.

## Excluded

- RetinaNet or any other detector.
- Femoral-head or lesser-trochanter localization.
- DICOM pixel-spacing calibration.
- The 46-mm femoral-head fallback calibration.
- Extraction of the 10-cm ROI from a full hip or pelvic radiograph.
- Dorr classification and CTI measurement.

## Source-script details not stated explicitly in the manuscript

The supplied source training script also enabled an occlusion-bar augmentation and a
cortical-mask thickness perturbation. They are retained for source-code reproducibility.
Use `--disable-source-extra-augmentations` to train with only the augmentations explicitly
reported in the manuscript.

The original source contained a verticality term that is constant for square patches and
therefore does not provide a useful optimization gradient. It is not included here.

