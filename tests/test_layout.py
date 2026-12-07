"""Black-box tests for the layout helpers introduced by issue #38.

The seams are ``htrbench.layout.reading_order(polygons) -> list[int]`` and
``htrbench.layout.warp_polygon(image, polygon) -> numpy.ndarray``. Polygons
follow the PaddleOCR convention: an array of four ``(x, y)`` corner points
(shape ``(4, 2)``), as returned in ``rec_polys``/``dt_polys``.

Both tests fail with ``ModuleNotFoundError`` while the module does not exist —
the expected failure for this phase.
"""

import cv2
import numpy as np


def quad(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    """Axis-aligned quadrilateral with (x, y) corners, PaddleOCR convention."""
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


class TestReadingOrder:
    def test_returns_indices_top_to_bottom_left_to_right(self) -> None:
        from htrbench.layout import reading_order

        polygons = [
            quad(200, 10, 380, 40),  # row 1, right column
            quad(200, 90, 380, 120),  # row 3, right column
            quad(20, 10, 180, 40),  # row 1, left column
            quad(20, 50, 180, 80),  # row 2, left column
        ]

        assert reading_order(polygons) == [2, 0, 3, 1]

    def test_two_lines_in_the_same_vertical_band_order_left_to_right(self) -> None:
        from htrbench.layout import reading_order

        # Same band: tops differ by only a few pixels, so the horizontal
        # position decides the order.
        polygons = [
            quad(300, 14, 380, 44),
            quad(20, 10, 180, 40),
        ]

        assert reading_order(polygons) == [1, 0]

    def test_distinct_rows_order_by_vertical_position_even_when_reversed(self) -> None:
        from htrbench.layout import reading_order

        polygons = [
            quad(20, 200, 180, 230),
            quad(20, 100, 180, 130),
            quad(20, 10, 180, 40),
        ]

        assert reading_order(polygons) == [2, 1, 0]

    def test_single_polygon_returns_itself(self) -> None:
        from htrbench.layout import reading_order

        assert reading_order([quad(0, 0, 10, 10)]) == [0]

    def test_result_is_a_permutation_of_every_index(self) -> None:
        from htrbench.layout import reading_order

        polygons = [
            quad(200, 210, 380, 240),
            quad(20, 10, 180, 40),
            quad(200, 110, 380, 140),
            quad(20, 210, 180, 240),
            quad(200, 10, 380, 40),
            quad(20, 110, 180, 140),
        ]

        order = reading_order(polygons)

        assert sorted(order) == list(range(len(polygons)))
        assert order == [1, 4, 5, 2, 3, 0]


class TestWarpPolygon:
    def test_axis_aligned_quad_returns_the_expected_region(self) -> None:
        from htrbench.layout import warp_polygon

        image = np.full((120, 200, 3), 255, dtype=np.uint8)
        image[50:90, 30:110] = 17

        crop = warp_polygon(image, quad(30, 50, 110, 90))

        assert crop.shape == (40, 80, 3)
        assert np.array_equal(np.asarray(crop), image[50:90, 30:110])

    def test_rotated_quad_extracts_the_dark_ink(self) -> None:
        from htrbench.layout import warp_polygon

        image = np.full((200, 200, 3), 255, dtype=np.uint8)
        cv2.rectangle(image, (60, 80), (140, 120), (10, 10, 10), -1)

        # A 25-degree rotated rectangle around the dark patch.
        angle = np.deg2rad(25.0)
        center = np.array([100.0, 100.0])
        rotation = np.array(
            [
                [np.cos(angle), -np.sin(angle)],
                [np.sin(angle), np.cos(angle)],
            ]
        )
        corners = (
            center
            + rotation @ np.array([[-55.0, -35.0], [55.0, -35.0], [55.0, 35.0], [-55.0, 35.0]]).T
        )
        polygon = corners.T

        crop = np.asarray(warp_polygon(image, polygon))

        assert crop.size > 0
        assert crop.ndim in (2, 3)
        assert crop.shape[0] > 0 and crop.shape[1] > 0
        assert crop.mean() < 255 * 0.75, (
            "the warped crop must contain the dark ink of the rotated quadrilateral"
        )

    def test_white_background_quad_produces_a_blank_crop(self) -> None:
        from htrbench.layout import warp_polygon

        image = np.full((100, 100, 3), 255, dtype=np.uint8)

        crop = np.asarray(warp_polygon(image, quad(10, 10, 60, 40)))

        assert crop.size > 0
        assert crop.min() == 255 and crop.max() == 255
