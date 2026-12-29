import numpy as np
import pytest

from fog_analysis import analyse, read_frame


def write(folder, name, rows):
    np.savetxt(folder / name, np.array(rows, dtype=float))


def test_values_are_per_frame(tmp_path):
    # x, y, z, strength, id
    near, far = [1, 0, 0, 10, 0], [10, 0, 0, 30, 1]
    write(tmp_path, "0.csv", [near, far])
    write(tmp_path, "1.csv", [far, far])
    result = analyse(tmp_path, 3)
    assert result["frames"] == 2
    assert result["points"] == 2
    assert result["near"] == 0.5
    assert result["beyond"] == 1.5
    assert result["strength"] == pytest.approx(25)
    assert result["points_per_bin"][10] == pytest.approx(1.5)


def test_radar_strength_is_not_the_doppler_speed(tmp_path):
    write(tmp_path, "0.csv", [[3, 4, 0, -0.2, 40]])
    assert analyse(tmp_path, 4)["strength"] == pytest.approx(40)


def test_frame_without_detections_counts_as_zero(tmp_path):
    write(tmp_path, "0.csv", [[5, 0, 0, 10, 0], [5, 0, 0, 10, 1]])
    (tmp_path / "1.csv").touch()
    assert read_frame(tmp_path / "1.csv").shape[0] == 0
    assert analyse(tmp_path, 3)["points"] == 1


def test_missing_folder_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        analyse(tmp_path / "nothing", 3)
