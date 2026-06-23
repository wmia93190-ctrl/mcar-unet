# MCAR U-Net

Dual-channel U-Net segmentation of the cortical compartment and medullary cavity from a
**pre-cropped 10-cm proximal femoral shaft ROI** on an anteroposterior radiograph.

This repository intentionally begins after ROI localization. It does **not** include
RetinaNet, landmark detection, physical-length calibration, or cropping from a full hip or
pelvic radiograph.

> Research software only. This code is not a medical device and must not be used for
> diagnosis or clinical decision-making without independent validation and regulatory
> review.

## Method

1. Accept a standardized 10-cm ROI whose superior edge is aligned with the inferior border
   of the lesser trochanter and whose vertical direction runs proximal to distal.
2. Construct two input channels:
   - percentile-clipped and normalized raw radiographic intensity;
   - contrast-limited adaptive histogram equalization (CLAHE).
3. Segment three classes with a compact U-Net:
   - `0`: background;
   - `1`: medullary cavity;
   - `2`: cortical bone.
4. Perform Gaussian-weighted sliding-window inference.
5. Refine the prediction with the exact post-processing used for the manuscript results:
   - retain up to two cortical components using normalized area/intensity scores
     (`0.4`/`0.6`);
   - fill holes in the retained cortical mask;
   - constrain the provisional medullary mask between left and right cortical support and
     retain its largest connected component;
   - combine cortex and provisional medulla, apply binary closing with a disk radius of
     `10` pixels, and fill the enclosed bone region;
   - define the final medullary cavity as the filled bone region minus cortical bone.
6. Compute the medullary-to-cortical area ratio:

   `MCAR = medullary pixel area / cortical pixel area`

The inference command reports MCAR for the full ROI and for four equal-height 2.5-cm
sections, ordered from proximal to distal. To reproduce the web implementation exactly,
section height uses integer division; any trailing rows when ROI height is not divisible by
four are excluded from section-level values but remain included in full-ROI MCAR.

See [docs/METHOD_SCOPE.md](docs/METHOD_SCOPE.md) for the exact boundary between this
repository and the detector/calibration stages described in the full pipeline.
The manuscript-ready description of the previously omitted post-processing is provided in
[docs/MANUSCRIPT_METHODS_CORRECTION.md](docs/MANUSCRIPT_METHODS_CORRECTION.md).

## Installation

Python 3.9 or newer is recommended. Install PyTorch using the command appropriate for your
CUDA version, then install this project:

```bash
git clone https://github.com/YOUR_ACCOUNT/mcar-unet.git
cd mcar-unet
python -m pip install -e .
```

For a CPU-only environment, the dependency resolver may install a CPU PyTorch build. For
GPU installation instructions, see the official PyTorch website.

## Data layout

The training command expects:

```text
DATA_ROOT/
├── images/
│   ├── case001.nrrd
│   └── case002.nrrd
└── labels/
    ├── case001_label.nrrd
    └── case002_label.nrrd
```

Each image and label must be a matching 2-D NRRD. Labels must use values `0`, `1`, and `2`
as defined above.

ROI assumptions:

- the image is already cropped to the standardized 10-cm region;
- the shaft is approximately vertical;
- image rows run from proximal to distal;
- left and right cortices lie on opposite horizontal sides of the medullary cavity;
- training and inference use the same intensity representation.

No source radiographs or annotations are included.

## Training

```bash
python train.py \
  --data-root /path/to/DATA_ROOT \
  --output-dir checkpoints \
  --epochs 120 \
  --batch-size 8 \
  --learning-rate 5e-5
```

Defaults reproduce the source script's patch size (`256`), Adam optimizer, class weights,
and augmentation probabilities. The original script also used occlusion-bar and
cortical-thickness perturbations that were not stated explicitly in the manuscript. To use
only the reported rotation, shear, and gamma augmentations:

```bash
python train.py \
  --data-root /path/to/DATA_ROOT \
  --disable-source-extra-augmentations
```

Checkpoints and a CSV training log are written to `--output-dir`.

## Inference

The trained checkpoint used by the source implementation is included at
`checkpoints/best_unet_dual.pth` (approximately 22 MB). Its SHA-256 checksum is:

```text
2393c56d8a8e6eee8c209ed6fe3521f30706fa07a17efe9b33a20ab068afb800
```

```bash
python infer.py \
  --input-dir /path/to/cropped_rois \
  --weights checkpoints/best_unet_dual.pth \
  --output-dir outputs \
  --closing-radius 10
```

Outputs:

- one `*_pred.nrrd` segmentation per ROI;
- `mcar_results.csv` containing full-ROI and four section-level MCAR values.

The refactored model retains the original module names and can load checkpoints produced by
the supplied `trainnew.py` script.

## Reproducibility notes

- The original development split was random 80:20. This implementation uses `--seed 42`
  by default and records command arguments in each checkpoint.
- Validation is patch-based, matching the supplied source implementation.
- Exact results still depend on the dataset version, annotations, split, library versions,
  hardware, and whether source-only augmentations are enabled.
- The post-processing in this repository follows the Hugging Face Space implementation
  used to generate the reported results (`daiyu11/mcar-bone-screening`, app commit
  `2e35788`).

## Citation

The associated manuscript is currently under peer review and has no final journal citation
or DOI. Until a public preprint or final article is available, please cite the software and
refer to the manuscript as:

```text
Mia-1129 and contributors. MCAR U-Net: Dual-channel cortical and medullary
segmentation from pre-cropped 10-cm proximal femoral ROIs. Version 0.1.0, 2026.
GitHub repository.

Associated manuscript: "Automated Proximal Femoral Cortical-Medullary Morphometry
on Routine Radiographs: A Technical Framework for Future Opportunistic Osteoporosis
Screening." Manuscript under review, 2026.
```

Please replace this provisional entry with the final bibliographic record after publication.

## License

Released under the MIT License. The license permits use, copying, modification,
redistribution, and commercial use, provided that the copyright and license notice are
retained. The software is provided without warranty.
