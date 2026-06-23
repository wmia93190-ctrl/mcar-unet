"""Anatomy-constrained connected-component post-processing."""

import numpy as np
from scipy.ndimage import binary_fill_holes, label

BACKGROUND = 0
MEDULLA = 1
CORTEX = 2


def keep_topk_by_area(mask: np.ndarray, k: int = 1) -> np.ndarray:
    components, count = label(mask)
    if count == 0:
        return mask.astype(bool)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    selected = np.argsort(sizes)[::-1][:k]
    selected = selected[sizes[selected] > 0]
    return np.isin(components, selected)


def keep_topk_weighted(
    mask: np.ndarray,
    image: np.ndarray,
    k: int = 2,
    area_weight: float = 0.4,
    intensity_weight: float = 0.6,
) -> np.ndarray:
    components, count = label(mask)
    if count == 0:
        return mask.astype(bool)

    identifiers = np.arange(1, count + 1)
    areas = np.array([(components == i).sum() for i in identifiers], dtype=np.float32)
    intensities = np.array(
        [image[components == i].mean() for i in identifiers],
        dtype=np.float32,
    )
    normalized_areas = areas / (areas.max() + 1e-6)
    normalized_intensities = intensities / (intensities.max() + 1e-6)
    scores = area_weight * normalized_areas + intensity_weight * normalized_intensities
    selected = identifiers[np.argsort(scores)[::-1][:k]]
    return np.isin(components, selected)


def anatomy_constrained_postprocess(
    prediction: np.ndarray,
    image: np.ndarray,
    cortex_components: int = 2,
    area_weight: float = 0.4,
    intensity_weight: float = 0.6,
) -> np.ndarray:
    raw_cortex = prediction == CORTEX
    raw_medulla = prediction == MEDULLA

    clean_cortex = keep_topk_weighted(
        raw_cortex,
        image,
        k=cortex_components,
        area_weight=area_weight,
        intensity_weight=intensity_weight,
    )

    has_cortex_on_left = np.maximum.accumulate(clean_cortex, axis=1)
    has_cortex_on_right = np.maximum.accumulate(clean_cortex[:, ::-1], axis=1)[:, ::-1]
    containment_region = has_cortex_on_left & has_cortex_on_right

    clean_medulla = keep_topk_by_area(raw_medulla & containment_region, k=1)
    clean_medulla = binary_fill_holes(clean_medulla)

    output = np.zeros_like(prediction, dtype=np.uint8)
    output[clean_medulla] = MEDULLA
    output[clean_cortex] = CORTEX
    return output


def compute_mcar(label_map: np.ndarray) -> float:
    cortical_area = int(np.count_nonzero(label_map == CORTEX))
    medullary_area = int(np.count_nonzero(label_map == MEDULLA))
    if cortical_area == 0:
        return float("nan")
    return medullary_area / cortical_area


def compute_section_mcar(label_map: np.ndarray, sections: int = 4) -> list[float]:
    """Compute proximal-to-distal MCAR in equal-height ROI sections."""
    return [compute_mcar(section) for section in np.array_split(label_map, sections, axis=0)]
