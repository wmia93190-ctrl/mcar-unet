# Proposed Methods correction

The submitted manuscript should be amended because the reported results were generated
with additional morphological reconstruction steps that are not fully described in the
current Methods section.

## Suggested replacement paragraph

After U-Net inference, candidate cortical components were ranked using a weighted score
combining normalized connected-component area and mean radiographic intensity, with weights
of 0.4 and 0.6, respectively, and the two highest-scoring components were retained. Holes
within the retained cortical mask were filled. A horizontal containment mask was then
constructed by identifying pixels supported by retained cortex on both the left and right
sides. The provisional medullary prediction was restricted to this containment region, and
only its largest connected component was retained. The retained cortical and provisional
medullary masks were combined into an osseous mask and subjected to binary morphological
closing using a disk-shaped structuring element with a radius of 10 pixels. To permit
continuous reconstruction at the proximal and distal ROI boundaries, one foreground row
was temporarily padded at both boundaries before binary hole filling and removed
afterward. The final medullary cavity was defined as the filled osseous region excluding
the retained cortical mask. The cortical mask was assigned precedence where the two output
classes overlapped.

## Suggested reproducibility sentence

For longitudinal analysis, the ROI height was divided by four using integer division and
MCAR was calculated separately in each proximal-to-distal section; when the ROI height was
not exactly divisible by four, residual distal rows were excluded from section-level
calculations but retained for whole-ROI MCAR.

## Editorial note

The structuring-element radius is specified in pixels, not millimetres. If all ROIs were
resized or constructed at a common pixel scale before inference, state that explicitly.
Otherwise, acknowledge that the physical size represented by 10 pixels can vary between
images.

