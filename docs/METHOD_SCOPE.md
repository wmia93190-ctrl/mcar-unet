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
- Cortical-mask hole filling.
- Topological medullary containment and largest-component retention.
- Binary closing of the combined osseous mask with a disk radius of 10 pixels.
- Superior/inferior boundary padding followed by hole filling of the closed osseous mask.
- Final medullary reconstruction as the filled osseous mask minus the cortical mask.
- MCAR calculation as medullary pixel area divided by cortical pixel area.

## Excluded

- RetinaNet or any other detector.
- Femoral-head or lesser-trochanter localization.
- DICOM pixel-spacing calibration.
- The 46-mm femoral-head fallback calibration.
- Extraction of the 10-cm ROI from a full hip or pelvic radiograph.
- Dorr classification and CTI measurement.

## Source-script details not stated explicitly in the manuscript

The manuscript results were generated with the morphological reconstruction described
above, as implemented in the Hugging Face Space `daiyu11/mcar-bone-screening` at app commit
`2e35788`. The submitted Methods text mentions containment, connected-component retention,
and hole filling, but does not fully state the cortical hole filling, 10-pixel disk closing,
boundary-padding step, or final medullary reconstruction. A proposed correction is provided
in `docs/MANUSCRIPT_METHODS_CORRECTION.md`.

The supplied source training script also enabled an occlusion-bar augmentation and a
cortical-mask thickness perturbation. They are retained for source-code reproducibility.
Use `--disable-source-extra-augmentations` to train with only the augmentations explicitly
reported in the manuscript.

The original source contained a verticality term that is constant for square patches and
therefore does not provide a useful optimization gradient. It is not included here.

