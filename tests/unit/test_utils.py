from strideprint import utils

PHYPHOX_CSV = '"Time (s)","X (m/s^2)","Y (m/s^2)","Z (m/s^2)"\n0.0,0.1,9.8,0.2\n0.5,0.3,9.7,0.4\n'


def _write_phyphox_export(directory) -> None:
    for name in ("Accelerometer.csv", "Gyroscope.csv"):
        (directory / name).write_text(PHYPHOX_CSV)


def test_read_phyphox(tmp_path):
    _write_phyphox_export(tmp_path)

    result = utils.read_phyphox(tmp_path / "Accelerometer.csv", "accel")

    assert list(result.columns) == ["subject", "activity", "timestamp", "x", "y", "z", "sensor"]
    assert list(result["timestamp"]) == [0, 500_000_000]
    assert list(result["y"]) == [9.8, 9.7]
    assert (result["sensor"] == "accel").all()


def test_phyphox_to_recording_combines_both_sensors(tmp_path):
    _write_phyphox_export(tmp_path)

    result = utils.phyphox_to_recording(tmp_path)

    assert result["sensor"].value_counts().to_dict() == {"gyro": 2, "accel": 2}
    assert list(result.index) == [0, 1, 2, 3]
