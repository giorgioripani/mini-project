"""
Rectification of event coordinates into the map camera.

The event camera (cam1) and the frame camera (cam0) see the scene through a beamsplitter, but each has its own
intrinsics, its own lens distortion and a small rotation with respect to the other. The 3D map was built from
undistorted cam0 frames, using the pinhole camera in map_camera.txt. For our event queries to be localized in that
map, every event pixel has to be moved to where it would appear in that same map camera.

"""

from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

from vamr.eds_io import load_calib
from vamr.maps import resolve_map
from vamr.wp1.undistortion import read_map_intrinsics

REPO_ROOT = Path(__file__).resolve().parents[3]  # mini-project/


def build_rectification_mapping(
    event_camera_intrinsics: NDArray,
    event_camera_distortion: NDArray,
    map_camera_intrinsics: NDArray,
    T_event_map: NDArray,
    image_pixel_width: int,
    image_pixel_height: int,
) -> tuple[NDArray, NDArray, NDArray]:
    """
    Builds a lookup table that maps every pixel (x, y) of the event camera to its position (x', y') in the map camera,
    after removing the event camera's lens distortion and rotating it into the orientation of the map camera.

    Inputs:
        event_camera_intrinsics: (3, 3) K of the event camera (cam1), from load_calib()["cam1"].K
        event_camera_distortion: (4,)   radtan distortion (k1, k2, p1, p2) of cam1, from load_calib()["cam1"].D
        map_camera_intrinsics:   (3, 3) K of the map camera, built from map_camera.txt IN OPENCV CONVENTION:
                                 map_camera.txt stores cx, cy with COLMAP's +0.5 (top-left pixel centre = (0.5, 0.5)),
                                 so subtract 0.5 from cx and cy before building this K.
        T_event_map:             (4, 4) transform from map camera (cam0) coordinates to event-camera (cam1) coordinates,
                                 p_event = T_event_map @ p_map. This is load_calib()["T_cam1_cam0"].
        image_pixel_width/height: size of the event sensor and of the map image (both 640 x 480 in EDS).

    Returns:
        map_x, map_y: (H, W) float32. For event pixel (x, y): new position = (map_x[y, x], map_y[y, x]).
        valid:        (H, W) bool. True where the rectified pixel lands inside the map image after rounding to the
                      nearest pixel (see rectify_events), i.e. -0.5 <= x' < W - 0.5 and -0.5 <= y' < H - 0.5.
    """
    W, H = image_pixel_width, image_pixel_height

    # Intrinsics and distortion of the event camera (cam1)
    K_event_cam = event_camera_intrinsics
    D_event_cam = event_camera_distortion

    # Rotation that brings a direction expressed in the event-camera frame into the map-camera frame.
    # T_event_map maps map -> event, so its rotation part is R_event_map; the inverse rotation is its transpose.
    R_map_event = T_event_map[:3, :3].T

    # Intrinsics of the map camera (OpenCV convention, see docstring)
    K_map_cam = map_camera_intrinsics

    """
    We use classic undistortion and rectification: we undistort and normalize the pixel coordinates, which gives the
    ray from the camera centre through the pixel, expressed in the event-camera frame. We then purely rotate that ray
    into the frame of the map camera. We don't consider the translation between the cameras: they share the image
    through a beamsplitter, so their optical centres almost coincide (a few mm apart) and a pure rotation is a good
    approximation. Once we have the rotated ray, we project it back to absolute pixel coordinates with the intrinsics
    of the map camera.

    All pixels are processed at once (vectorized) instead of one by one: N = H * W pixels.
    """

    pixel_x, pixel_y = np.meshgrid(np.arange(W), np.arange(H))

    # cv2.undistortPoints wants the points as an (N, 1, 2) float array, each point stored as (x, y).
    event_pixels = (
        np.stack([pixel_x.ravel(), pixel_y.ravel()], axis=-1)
        .astype(np.float64)
        .reshape(-1, 1, 2)
    )

    # cv2.undistortPoints removes the lens distortion AND divides by K, so it returns
    # normalized, undistorted image coordinates (x_n, y_n) on the plane z = 1 of the event camera.
    # Output shape (N, 1, 2) -> flatten to (N, 2).
    normalized_undistorted_event = cv2.undistortPoints(
        event_pixels, K_event_cam, D_event_cam
    ).reshape(-1, 2)

    # Appending z = 1 to (x_n, y_n) gives the direction of the ray from the event camera's centre through the pixel.
    # Shape (N, 3): one ray per row.
    rays_event_frame = np.hstack(
        [normalized_undistorted_event, np.ones((len(normalized_undistorted_event), 1))]
    )

    # Rotate the rays into the map-camera frame (rectification)
    # For a single ray (column vector) this is r_map = R_map_event @ r_event. With one ray per ROW we transpose,
    # rotate all columns at once, and transpose back. Shape (N, 3).
    rays_map_frame = (R_map_event @ rays_event_frame.T).T

    # Project with the map camera -> absolute pixel coordinates in the map image
    # Homogeneous pixel coordinates: (u, v, w) = K_map @ r_map; the pixel is (u / w, v / w).
    pixels_map_homogeneous = (K_map_cam @ rays_map_frame.T).T
    map_pixel_x = pixels_map_homogeneous[:, 0] / pixels_map_homogeneous[:, 2]
    map_pixel_y = pixels_map_homogeneous[:, 1] / pixels_map_homogeneous[:, 2]

    # Back to image layout (H, W), so that the new position of event pixel (x, y) is map_x[y, x], map_y[y, x].
    map_x = map_pixel_x.reshape(H, W).astype(np.float32)
    map_y = map_pixel_y.reshape(H, W).astype(np.float32)

    # Create a boolean mask to indicate which pixel coordinates of the event camera we transform from are valid.
    # The ray must be in front of the image and the pixel in the map camera must land inside the image frame.

    # the 0.5s are because we round the event pixel in dictionary (float) to the nearest whole number before checking if it is valid

    in_front = (rays_map_frame[:, 2] > 0).reshape(H, W)
    valid = (
        in_front
        & (map_x >= -0.5)
        & (map_x < W - 0.5)
        & (map_y >= -0.5)
        & (map_y < H - 0.5)
    )

    return map_x, map_y, valid


def rectify_events(
    events: dict[str, NDArray],
    map_x: NDArray,
    map_y: NDArray,
    valid: NDArray,
) -> dict[str, NDArray]:
    """
    Takes a chunk of events and returns the same events in the same dictionary format, but with rectified image
    coordinates (positions in the map camera), rounded to the nearest pixel. Events that land outside the map image
    are removed.

    Inputs:
        events: dict from eds_io.load_events / events_between, all arrays of length E (event i = index i in each):
                "x", "y": float32 sensor column / row (whole numbers), "t": float64 seconds, "p": int8 +-1
        map_x, map_y, valid: (H, W) outputs of build_rectification_mapping

    Returns:
        dict with the same keys, arrays of length E_kept <= E:
                "x", "y": float32 rectified column / row, rounded to whole pixels, inside 0..W-1 / 0..H-1
                "t", "p": unchanged values of the kept events
    """

    H, W = map_x.shape

    # NumPy arrays can only be indexed with integers; events["x"] / events["y"] are float32 holding whole numbers.
    x_idx = events["x"].astype(int)
    y_idx = events["y"].astype(int)

    # Look up `valid` at each event's sensor pixel. Remember the table is indexed [row, column] = [y, x].
    keep = valid[y_idx, x_idx]

    # Look up map_x and map_y at the sensor pixels of the KEPT events only.
    rectified_x = map_x[y_idx[keep], x_idx[keep]]
    rectified_y = map_y[y_idx[keep], x_idx[keep]]

    # Round values of returned rectified pixel coordinates. Will be called as ints when constructing the event voxel.
    rectified_x = np.rint(rectified_x).astype(np.float32)
    rectified_y = np.rint(rectified_y).astype(np.float32)

    # t and p must be filtered with the SAME "keep" mask, so that index i still describes one event in every array.
    rectified_events = {
        "x": rectified_x,
        "y": rectified_y,
        "t": events["t"][keep],
        "p": events["p"][keep],
    }

    return rectified_events

# these next two functions are used when managing and separating event windows
def load_map_camera(map_camera_path: str | Path) -> tuple[NDArray, int, int]:
    """
    map_camera.txt ("PINHOLE W H fx fy cx cy", COLMAP convention with +0.5) -> (K_map in OpenCV convention, W, H).
    The -0.5 conversion lives only here.
    """
    W, H, (fx, fy, cx, cy) = read_map_intrinsics(map_camera_path)
    K_map = np.array(
        [
            [fx, 0, cx - 0.5],
            [0, fy, cy - 0.5],
            [0, 0, 1],
        ]
    )
    return K_map, W, H


def rectification_from_config(configs: dict) -> dict[str, NDArray]:
    """
    Everything needed to rectify events, from the paths in wp2_configs.yaml: {"map_x", "map_y", "valid"}.
    Build once (notebook / run setup) and pass it on.
    The map camera is the one of the map paths.map. RGB map (cam0): undistortion + rotation cam1 -> cam0 + projection
    with map_camera.txt. E2VID map (cam1): its map camera is the undistorted event camera, so no rotation (identity),
    only undistortion + projection with map_camera.txt.
    """
    the_map = resolve_map(configs["paths"]["map"])
    #added by GR to not rectify
    if configs["rectification"]["where"] == "none":
        _, W, H = load_map_camera(the_map.map_camera)
        pixel_y, pixel_x = np.mgrid[0:H, 0:W]
        return {"map_x": pixel_x.astype(np.float32), "map_y": pixel_y.astype(np.float32),
                "valid": np.ones((H, W), dtype=bool)}


    calib = load_calib(REPO_ROOT / configs["paths"]["calib"])
    K_map, W, H = load_map_camera(the_map.map_camera)
    T_event_map = np.eye(4) if the_map.e2vid else calib["T_cam1_cam0"]
    map_x, map_y, valid = build_rectification_mapping(
        calib["cam1"].K, calib["cam1"].D, K_map, T_event_map, W, H
    )
    return {"map_x": map_x, "map_y": map_y, "valid": valid}
