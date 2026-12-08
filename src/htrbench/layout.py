"""Layout helpers for the paragraph pipeline: reading order and polygon warps."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt


def reading_order(polygons: Sequence[npt.NDArray[np.floating]]) -> list[int]:
    """Return polygon indices in reading order.

    Polygons follow the PaddleOCR convention: four ``(x, y)`` corners, usually
    ordered top-left, top-right, bottom-right, bottom-left. Lines are ordered
    top to bottom; polygons whose vertical centres fall inside the same
    vertical band are ordered left to right.
    """
    if polygons is None or len(polygons) == 0:
        return []

    points = [np.asarray(polygon, dtype=float) for polygon in polygons]
    centres: list[float] = []
    heights: list[float] = []
    for point in points:
        ys = point[:, 1]
        centres.append(float((ys.min() + ys.max()) / 2.0))
        heights.append(float(ys.max() - ys.min()))

    tolerance = 0.5 * float(np.median(heights))
    sorted_indices = sorted(range(len(points)), key=lambda index: centres[index])

    bands: list[list[int]] = []
    current: list[int] = [sorted_indices[0]]
    for index in sorted_indices[1:]:
        if abs(centres[index] - centres[current[0]]) <= tolerance:
            current.append(index)
        else:
            bands.append(current)
            current = [index]
    bands.append(current)

    ordered: list[int] = []
    for band in bands:
        band.sort(key=lambda index: (float(points[index][:, 0].min()), centres[index]))
        ordered.extend(band)
    return ordered


def warp_polygon(
    image: npt.NDArray[np.uint8], polygon: npt.NDArray[np.floating]
) -> npt.NDArray[np.uint8]:
    """Extract the quadrilateral region of ``image`` into an upright crop."""
    source = np.asarray(polygon, dtype=np.float32).reshape(4, 2)
    top_left, top_right, bottom_right, bottom_left = source

    width = int(
        round(
            max(
                float(np.linalg.norm(top_right - top_left)),
                float(np.linalg.norm(bottom_right - bottom_left)),
            )
        )
    )
    height = int(
        round(
            max(
                float(np.linalg.norm(bottom_left - top_left)),
                float(np.linalg.norm(bottom_right - top_right)),
            )
        )
    )
    width = max(width, 1)
    height = max(height, 1)

    destination = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    return np.asarray(cv2.warpPerspective(image, matrix, (width, height)), dtype=np.uint8)


__all__ = ["reading_order", "warp_polygon"]
