"""Unit tests for vamr.pose.lift_matches_to_3d on a tiny hand-made map.

Run with:  python tests/test_lift.py   (or `pytest tests/` if pytest is installed)
For the end-to-end check against hloc, see scripts/compare_with_hloc_demo.py.
"""
from types import SimpleNamespace

import numpy as np

from vamr.pose import lift_matches_to_3d


class FakeMap:
    """Just enough of pycolmap.Reconstruction for lift_matches_to_3d.

    images: {name: [3D point id or None for each keypoint]}
    points: {3D point id: xyz}
    """

    def __init__(self, images, points):
        self._images = {
            name: SimpleNamespace(points2D=[
                SimpleNamespace(point3D_id=-1 if pid is None else pid,
                                has_point3D=(lambda pid=pid: pid is not None))
                for pid in ids])
            for name, ids in images.items()
        }
        self.points3D = {pid: SimpleNamespace(xyz=np.asarray(xyz, float)) for pid, xyz in points.items()}

    def find_image_with_name(self, name):
        return self._images.get(name)


# 3D points 10, 11, 12. Map image A: keypoints 0..3 -> 10, None, 11, 12. Map image B: 0..2 -> 11, 10, None.
MAP = FakeMap(
    images={"map/A.png": [10, None, 11, 12], "map/B.png": [11, 10, None]},
    points={10: [1, 0, 5], 11: [0, 1, 5], 12: [1, 1, 5]},
)
KP_QUERY = np.array([[100.0, 50.0], [200.0, 60.0], [300.0, 70.0], [400.0, 80.0]])


def test_basic_lifting_and_half_pixel_shift():
    out = lift_matches_to_3d(KP_QUERY, [("map/A.png", np.array([[0, 0], [2, 3]]))], MAP)
    assert list(out["query_idx"]) == [0, 2]
    assert list(out["point3D_ids"]) == [10, 12]
    assert np.allclose(out["uv"], [[100.5, 50.5], [300.5, 70.5]])  # COLMAP convention
    assert np.allclose(out["xyz"], [[1, 0, 5], [1, 1, 5]])


def test_untriangulated_map_keypoints_are_dropped():
    # A's keypoint 1 has no 3D point
    out = lift_matches_to_3d(KP_QUERY, [("map/A.png", np.array([[1, 1], [3, 2]]))], MAP)
    assert list(out["query_idx"]) == [3] and list(out["point3D_ids"]) == [11]


def test_same_pair_via_two_images_is_kept_once():
    # query kp 0 -> 3D point 10 via A (kp 0) and via B (kp 1): one pair, not two
    out = lift_matches_to_3d(KP_QUERY, [("map/A.png", np.array([[0, 0]])),
                                        ("map/B.png", np.array([[0, 1]]))], MAP)
    assert list(out["query_idx"]) == [0] and list(out["point3D_ids"]) == [10]


def test_one_keypoint_to_different_points_keeps_both():
    # query kp 0 -> 10 via A, but -> 11 via B (one of them is a wrong match; RANSAC decides)
    out = lift_matches_to_3d(KP_QUERY, [("map/A.png", np.array([[0, 0]])),
                                        ("map/B.png", np.array([[0, 0]]))], MAP)
    assert list(out["query_idx"]) == [0, 0] and list(out["point3D_ids"]) == [10, 11]


def test_pairs_are_grouped_by_query_keypoint_like_hloc():
    # first-seen query keypoint first, all its 3D points together
    out = lift_matches_to_3d(KP_QUERY, [("map/A.png", np.array([[0, 0], [1, 2]])),
                                        ("map/B.png", np.array([[0, 0], [2, 1]]))], MAP)
    assert list(out["query_idx"]) == [0, 0, 1, 2]
    assert list(out["point3D_ids"]) == [10, 11, 11, 10]


def test_unknown_map_image_and_no_matches():
    out = lift_matches_to_3d(KP_QUERY, [("map/not_registered.png", np.array([[0, 0]]))], MAP)
    assert out["uv"].shape == (0, 2) and out["xyz"].shape == (0, 3)
    out = lift_matches_to_3d(KP_QUERY, [("map/A.png", np.zeros((0, 2), int))], MAP)
    assert len(out["uv"]) == 0


def test_float16_keypoints_keep_the_half_pixel():
    # hloc stores keypoints as float16; adding 0.5 in float16 loses it above 1024 px
    kp16 = np.array([[1500.0, 10.0]], dtype=np.float16)
    assert float((kp16 + np.float16(0.5))[0, 0]) == 1500.0  # the problem: the 0.5 is lost
    out = lift_matches_to_3d(kp16, [("map/A.png", np.array([[0, 0]]))], MAP)
    assert out["uv"][0, 0] == 1500.5  # we convert to float64 first


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
