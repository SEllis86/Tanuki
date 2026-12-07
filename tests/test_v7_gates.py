"""v7 size gates on synthetic masks: the stage 3 field-fraction cap and the MSI rescue refusal. No data needed;
the stage 2 tests are skipped where Cellpose is not installed (the module imports it)."""
import numpy as np
import pytest


def test_stage3_drops_objects_over_field_fraction():
    from tanuki.stage3_features import compute_morphology_and_multiple_intensities
    masks = np.zeros((100, 100), dtype=np.int32)
    masks[0:30, 0:30] = 1        # 900 px = 9% of the field
    masks[40:100, 40:100] = 2    # 3600 px = 36% of the field
    cube = np.random.default_rng(0).random((100, 100, 2)).astype(np.float32)
    image = np.zeros((100, 100), dtype=np.uint8)
    args = (masks, {"raw": cube}, image, [100.0, 200.0])
    kept, _ = compute_morphology_and_multiple_intensities(*args, min_area_px=50, native_msi_shape=(10, 10),
                                                          max_fraction_of_field=0.20)
    assert kept["mask_id"].tolist() == [1]
    both, results = compute_morphology_and_multiple_intensities(*args, min_area_px=50, native_msi_shape=(10, 10),
                                                                max_fraction_of_field=None)
    assert both["mask_id"].tolist() == [1, 2]
    assert np.isclose(results["raw"]["mean"].set_index("mask_id").loc[2, "mz_200.0000"],
                      cube[40:100, 40:100, 1].mean())


def test_msi_rescue_refuses_blobs_too_large_to_be_one_cell():
    pytest.importorskip("cellpose")
    from tanuki.stage2_segmentation import msi_rescue_masks
    masks = np.zeros((200, 200), dtype=np.int32)
    ion = np.zeros((200, 200), dtype=np.uint8)
    ion[10:20, 10:20] = 255          # 100 px: rescued
    ion[100:180, 100:180] = 255      # 6400 px: refused
    out, added, refused = msi_rescue_masks(masks, ion, min_area_px=20, open_px=0, max_area_px=2000)
    assert len(added) == 1 and int((out == added[0]).sum()) == 100
    assert int(refused.max()) == 1 and int((refused > 0).sum()) == 6400
    assert not np.any(out[refused > 0])


def test_align_to_msi_frame_shift_and_identity():
    pytest.importorskip("cellpose")
    from tanuki.stage2_segmentation import align_to_msi_frame
    labels = np.zeros((8, 12), dtype=np.int32)
    labels[3:5, 2:4] = 7
    assert np.array_equal(align_to_msi_frame(labels, -1, 0, 0), labels)
    shifted = align_to_msi_frame(labels, -1, 2, 1)
    assert np.array_equal(np.argwhere(shifted == 7), np.argwhere(labels == 7) + [1, 2])
