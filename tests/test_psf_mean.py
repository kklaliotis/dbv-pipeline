import numpy as np
import pytest

pytest.importorskip("ceci")
from dbv_pipeline.psf import MeasurePSF


def test_psf_mean_averages_distinct_training_cells(tmp_path):
    rng = np.random.default_rng(0)
    cells = rng.random((3, 5, 5, 2)).astype(np.float32)          # three cells, two bands
    which = np.array([0, 0, 0, 0, 1, 2, 2])                       # cell 0 has four objects
    split = np.array([0, 0, 0, 0, 0, 0, 1], np.int8)              # the last object (cell 2) is validation
    np.save(tmp_path / "psf.npy", cells[which])
    np.savez(tmp_path / "meta.npz", split=split)

    psf_mean, ncells = MeasurePSF.compute_mean_psf_per_band(None, tmp_path, ["g", "r"])
    # one entry per cell, not per object; cell 2 still counts (one of its objects is in train)
    np.testing.assert_allclose(psf_mean, cells.astype(np.float64).mean(axis=0), rtol=1e-12)
    assert ncells == {"g": 3, "r": 3} and psf_mean.dtype == np.float64


def test_psf_mean_needs_training_objects(tmp_path):
    np.save(tmp_path / "psf.npy", np.ones((2, 5, 5, 1), np.float32))
    np.savez(tmp_path / "meta.npz", split=np.array([1, 2], np.int8))
    with pytest.raises(ValueError, match="training"):
        MeasurePSF.compute_mean_psf_per_band(None, tmp_path, ["g"])
