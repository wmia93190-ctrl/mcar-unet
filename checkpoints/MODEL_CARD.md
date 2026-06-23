# Model card: `best_unet_dual.pth`

## Intended use

Research segmentation of cortical bone and medullary cavity in standardized, pre-cropped
10-cm proximal femoral shaft ROIs from AP radiographs.

The checkpoint is not intended for diagnosis, treatment decisions, autonomous clinical
use, or application to uncropped full radiographs.

## Model

- Architecture: compact U-Net.
- Input: two channels, raw-intensity preprocessing and CLAHE preprocessing.
- Output classes: background (0), medullary cavity (1), cortical bone (2).
- Reported-result post-processing: weighted cortical component selection, cortical hole
  filling, horizontal medullary containment, largest provisional medullary component,
  10-pixel-radius disk closing of the combined osseous mask, boundary-assisted hole
  filling, and final medullary reconstruction as filled bone minus cortex.
- Parameters: 1,885,251.
- Source checkpoint epoch: 97.
- File size: 22,694,343 bytes.
- SHA-256:
  `2393c56d8a8e6eee8c209ed6fe3521f30706fa07a17efe9b33a20ab068afb800`.

## Limitations

- The training data are not distributed with this repository.
- Performance may change with acquisition system, projection, exposure, anatomy, pathology,
  ROI construction, and image preprocessing.
- External validation is required before use on a new population or imaging domain.
- The model does not localize the femur or construct the 10-cm ROI.
- The fixed 10-pixel morphological closing radius may represent different physical sizes
  if ROIs do not share a common pixel scale.
- The checkpoint may encode biases present in its development data.

## License

The checkpoint is distributed with this repository under the MIT License. Confirm that
this licensing choice is compatible with the underlying data permissions, institutional
policies, and co-author agreements.
