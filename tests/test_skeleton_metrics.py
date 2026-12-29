"""Branch points, trunks, branch ends and skeleton length of drawn cells whose answers are known. No data needed."""
import cv2
import numpy as np
import pytest


def draw_cell(n_processes, angle=0.0, body_radius=9, length=35, label=1, size=120, width=3):
    img = np.zeros((size, size), dtype=np.int32)
    c = size // 2
    if body_radius:
        cv2.circle(img, (c, c), body_radius, label, -1)
    for i in range(n_processes):
        t = np.deg2rad(angle + 360.0 * i / n_processes)
        cv2.line(img, (c, c), (int(round(c + length * np.cos(t))), int(round(c + length * np.sin(t)))), label, width)
    return img


def measure(masks):
    from tanuki.stage3_features import compute_morphology_and_multiple_intensities
    shapes, _ = compute_morphology_and_multiple_intensities(
        masks, {}, np.zeros(masks.shape, dtype=np.uint8), [], min_area_px=20)
    return shapes.set_index("mask_id")


@pytest.mark.parametrize("n_processes", [3, 4, 5])
def test_one_junction_is_one_branch_point_at_every_angle(n_processes):
    for angle in range(0, 90, 5):
        cell = measure(draw_cell(n_processes, angle)).loc[1]
        assert cell["branch_points"] == 1, angle
        assert cell["number_trunks"] == 1 and cell["number_non_trunk_branches"] == 0, angle
        assert cell["number_branch_ends"] == n_processes, angle


def test_a_branch_point_on_a_thin_process_is_not_a_trunk():
    img = draw_cell(3, width=1)
    cv2.line(img, (80, 60), (88, 45), 1, 1)       # side branch on the process that runs to the right
    cell = measure(img).loc[1]
    assert cell["branch_points"] == 2
    assert cell["number_trunks"] == 1 and cell["number_non_trunk_branches"] == 1
    assert cell["number_branch_ends"] == 4


def test_an_unbranched_cell_has_no_branch_points():
    cell = measure(draw_cell(2)).loc[1]
    assert cell["branch_points"] == 0 and cell["number_trunks"] == 0 and cell["number_branch_ends"] == 2


def test_skeleton_length_does_not_depend_on_the_angle():
    lengths = [measure(draw_cell(2, angle, body_radius=0)).loc[1, "total_object_skeleton_length"]
               for angle in range(0, 180, 15)]
    assert min(lengths) > 0.93 * 70 and max(lengths) < 1.10 * 70      # drawn 70 px long


def test_touching_cells_keep_their_own_counts():
    one = draw_cell(3, label=1)
    both = np.concatenate([one, draw_cell(4, angle=45, label=7)], axis=1)
    both[58:63, 90:150] = np.where(np.arange(90, 150) < 120, 1, 7)    # a bridge: the two cells touch
    cells = measure(both)
    assert cells.loc[1, "branch_points"] >= 1 and cells.loc[7, "branch_points"] >= 1
    alone = measure(np.where(both == 1, 1, 0).astype(np.int32)).loc[1]
    assert abs(cells.loc[1, "total_object_skeleton_length"] - alone["total_object_skeleton_length"]) <= 3
    assert cells.loc[1, "branch_points"] == alone["branch_points"]
