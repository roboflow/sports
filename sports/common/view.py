import cv2
import numpy as np
import numpy.typing as npt


def _coordinate_basis(points: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
    """Map centered, scaled coordinates back to the original point coordinates."""
    center = points.mean(axis=0, dtype=np.float64)
    scale = np.abs(points - center).max() or 1.0
    basis = np.eye(3)
    basis[:2, :2] *= scale
    basis[:2, 2] = center
    return basis


class ViewTransformer:
    def __init__(
        self, source: npt.NDArray[np.float32], target: npt.NDArray[np.float32]
    ) -> None:
        """
        Initialize the ViewTransformer with source and target points.

        Args:
            source (npt.NDArray[np.float32]): Source points for homography calculation.
            target (npt.NDArray[np.float32]): Target points for homography calculation.

        Raises:
            ValueError: If source and target do not have the same shape or if they are
                not 2D coordinates.
        """
        if source.shape != target.shape:
            raise ValueError("Source and target must have the same shape.")
        if source.shape[1] != 2:
            raise ValueError("Source and target points must be 2D coordinates.")
        if len(source) < 4:
            # cv2.findHomography raises cv2.error below four point pairs.
            raise ValueError("Homography matrix could not be calculated.")

        source = source.astype(np.float32)
        target = target.astype(np.float32)
        matrix, _ = cv2.findHomography(source, target)
        if matrix is None:
            raise ValueError("Homography matrix could not be calculated.")

        # Test rank in local coordinate frames so a large origin offset does not
        # dominate the numerical tolerance. Keep the original fit for projection.
        normalized = np.linalg.solve(
            _coordinate_basis(target), matrix @ _coordinate_basis(source)
        )
        if np.linalg.matrix_rank(normalized) < 3:
            raise ValueError("Homography matrix could not be calculated.")
        self.m = matrix

    def transform_points(
        self, points: npt.NDArray[np.float32]
    ) -> npt.NDArray[np.float32]:
        """
        Transform the given points using the homography matrix.

        Args:
            points (npt.NDArray[np.float32]): Points to be transformed.

        Returns:
            npt.NDArray[np.float32]: Transformed points.

        Raises:
            ValueError: If points are not 2D coordinates.
        """
        if points.size == 0:
            return points

        if points.shape[1] != 2:
            raise ValueError("Points must be 2D coordinates.")

        reshaped_points = points.reshape(-1, 1, 2).astype(np.float32)
        transformed_points = cv2.perspectiveTransform(reshaped_points, self.m)
        return transformed_points.reshape(-1, 2).astype(np.float32)

    def transform_image(
        self, image: npt.NDArray[np.uint8], resolution_wh: tuple[int, int]
    ) -> npt.NDArray[np.uint8]:
        """
        Transform the given image using the homography matrix.

        Args:
            image (npt.NDArray[np.uint8]): Image to be transformed.
            resolution_wh (Tuple[int, int]): Width and height of the output image.

        Returns:
            npt.NDArray[np.uint8]: Transformed image.

        Raises:
            ValueError: If the image is not either grayscale or color.
        """
        if len(image.shape) not in {2, 3}:
            raise ValueError("Image must be either grayscale or color.")
        return cv2.warpPerspective(image, self.m, resolution_wh)
