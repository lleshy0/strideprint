from unittest import mock

import pytest
from fastapi.testclient import TestClient

from strideprint import api
from strideprint.config import PathsConfig
from strideprint.gallery import Gallery

PHYPHOX_CSV = b'"Time (s)","X","Y","Z"\n0.00,0.1,9.8,0.2\n0.01,0.2,9.7,0.1\n'
FILES = {
    "accelerometer": ("Accelerometer.csv", PHYPHOX_CSV, "text/csv"),
    "gyroscope": ("Gyroscope.csv", PHYPHOX_CSV, "text/csv"),
}


@pytest.fixture
def gallery():
    """Mock gallery for the endpoint tests. Autospec makes calls with wrong arguments fail, like the real Gallery."""
    gallery = mock.create_autospec(Gallery, instance=True)
    gallery.__contains__.return_value = False
    with mock.patch.object(api, "gallery", gallery):
        yield gallery


@pytest.fixture
def client(gallery):
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_identify_returns_gallery_match(client, gallery):
    gallery.identify.return_value = (1601, 2.0)

    response = client.post("/identify", files=FILES)

    assert response.json() == {"subject": 1601}
    recording = gallery.identify.call_args.args[0]
    assert set(recording["sensor"]) == {"accel", "gyro"}


def test_identify_unknown_returns_null(client, gallery):
    gallery.identify.return_value = (None, 9.0)

    assert client.post("/identify", files=FILES).json() == {"subject": None}


def test_invalid_recording_is_bad_request(client, gallery):
    gallery.identify.side_effect = ValueError("Empty recording.")

    response = client.post("/identify", files=FILES)

    assert response.status_code == 400
    assert response.json() == {"detail": "Empty recording."}


def test_enroll_enrolls_and_saves(client, gallery):
    response = client.post("/enroll/7", files=FILES)

    assert response.json() == {"enrolled": 7}
    assert gallery.enroll.call_args.args[0] == 7
    gallery.save.assert_called_once_with(PathsConfig.gallery_path, 7)


def test_enroll_existing_subject_is_rejected(client, gallery):
    gallery.__contains__.return_value = True

    response = client.post("/enroll/7", files=FILES)

    assert response.status_code == 400
    gallery.enroll.assert_not_called()


def test_enroll_invalid_recording_is_bad_request(client, gallery):
    gallery.enroll.side_effect = ValueError("Empty recording.")

    response = client.post("/enroll/7", files=FILES)

    assert response.status_code == 400
    gallery.save.assert_not_called()
