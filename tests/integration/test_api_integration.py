import subprocess
import time
from pathlib import Path

import httpx2
import pytest

API_URL = "http://localhost:8000"
MLFLOW_URL = "http://localhost:8080"
COMPOSE_FILE = Path(__file__).parents[2] / "infra" / "docker-compose.yaml"
RECORDINGS = Path(__file__).parent / "data"
SUBJECT = 1  # enrolled into the empty test gallery


def _files(recording: str) -> dict:
    folder = RECORDINGS / recording
    return {
        "accelerometer": ("Accelerometer.csv", (folder / "Accelerometer.csv").read_bytes(), "text/csv"),
        "gyroscope": ("Gyroscope.csv", (folder / "Gyroscope.csv").read_bytes(), "text/csv"),
    }


def _wait_until_healthy(timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if httpx2.get(f"{API_URL}/health").status_code == 200:
                return
        except httpx2.TransportError:
            pass
        time.sleep(2)
    raise TimeoutError(f"API not healthy after {timeout} s")


@pytest.fixture(scope="module")
def enrolled():
    """Enroll the test subject once for whole module."""
    _wait_until_healthy()
    response = httpx2.post(f"{API_URL}/enroll/{SUBJECT}", files=_files("enrollment_recording_Bartek"), timeout=60)
    assert response.status_code == 200, response.text


def test_champion_model_is_registered():
    response = httpx2.get(
        f"{MLFLOW_URL}/api/2.0/mlflow/registered-models/alias", params={"name": "strideprint", "alias": "champion"}
    )
    assert response.status_code == 200


def test_identifies_enrolled_subject(enrolled):
    response = httpx2.post(f"{API_URL}/identify", files=_files("probe_recording_Bartek"), timeout=60)
    assert response.json() == {"subject": SUBJECT}


def test_unknown_person_is_null(enrolled):
    response = httpx2.post(f"{API_URL}/identify", files=_files("bad_recording"), timeout=60)
    assert response.json() == {"subject": None}


def test_duplicate_enrollment_is_rejected(enrolled):
    response = httpx2.post(f"{API_URL}/enroll/{SUBJECT}", files=_files("enrollment_recording_Bartek"), timeout=60)
    assert response.status_code == 400


def test_malformed_upload_is_bad_request(enrolled):
    files = {"accelerometer": ("a.csv", b"not a csv", "text/csv"), "gyroscope": ("g.csv", b"not a csv", "text/csv")}
    response = httpx2.post(f"{API_URL}/identify", files=files)
    assert response.status_code == 400


def test_enrollment_survives_restart(enrolled):
    subprocess.run(["docker", "compose", "-f", str(COMPOSE_FILE), "restart", "app"], check=True)
    _wait_until_healthy()

    response = httpx2.post(f"{API_URL}/identify", files=_files("probe_recording_Bartek"), timeout=60)
    assert response.json() == {"subject": SUBJECT}
