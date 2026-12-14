# strideprint

**It's surprisingly easy to identify you just from the way you walk.** 

**strideprint** takes as little as 15 seconds of phone accelerometer and gyroscope data to identify which known person it belongs to. It also recognizes when the subject is yet unknown, instead of giving a false prediction. It's trained on the [WISDM dataset](https://archive.ics.uci.edu/dataset/507/wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset) (51 people, walking only) and also works on live recordings from the [phyphox](https://phyphox.org) app.

## Why

The point of this project is to show how little it takes, and raise awareness about the importance of protecting against *biometric data* collection by third parties, particularly the less obvious types like *accelerometer* and *gyroscope* readings from our phones.

- **iPhone apps** can read the accelerometer and gyroscope without asking for any permission. The only prompt, "Motion & Fitness", covers Apple's step counts and activity data, not the raw sensors.
- **Websites** too: Chrome on Android exposes motion data through the `DeviceMotion` API without a prompt. (Safari on iOS does ask.)

Gait is a biometric. It can be used to identify you, and under GDPR it's special-category data. Yet a game, a fitness app or in many cases even a web page could collect enough of it in around a minute to recognise you later, across apps and devices. strideprint is a small, working demo of exactly that.

## How the model works

1. **Preprocessing** (PySpark): keep only WISDM data labelled as _walking_ , resample accelerometer and gyroscope readings onto a shared 20 Hz grid per subject.
2. **Features**: computed per 10s window. For both accel and gyro: std per axis, the three axis correlations, mean magnitude (resultant) - 14 features per window.
3. **Model**: I use sklearn's StandardScaler + LDA, which learns an embedding where windows of the same person cluster together.
4. **Gallery**: persons are then 'enrolled': their recordings converted into features, embedded, and their mean taken as their centroid. Then a live recording, called a probe, is matched to the nearest centroid. If it's further than a calibrated threshold (max_match_distance) away it's "unknown". New people are enrolled without retraining.

**Evaluation:** the model is trained using an 80/20 train-test split. The test subjects are each enrolled with half of their recording and identified from 30 s chunks of the other half, against a gallery of all 51 people. Test accuracy: **93%**. A model has to pass an accuracy check (0.9) to be served.

## Running it

**Requirements:** Docker Desktop, kind, kubectl, uv, make. Docker Desktop is needed because the Kubernetes pod reaches MLflow via `host.docker.internal`.

**1. Environment.** Install the Python dependencies and activate the venv:

```bash
uv sync
source .venv/bin/activate
```

**2. Data.** The WISDM phone data is included in `data/wisdm-dataset/raw/phone/`. Convert it and fill the gallery:

```bash
make build
docker run --rm -v "$PWD/data:/strideprint/data" strideprint python scripts/csv_to_parquet.py
make seed
```

Spark requires a local Java install, so we can use the strideprint docker image to run the script. Then it's good to seed the gallery with the WISDM subjects, since otherwise identification is trivial.

**3. Start everything.**

```bash
make cluster-up
```

This builds the image, starts MLflow, Airflow, Prometheus, Grafana, Alertmanager and Mailpit, trains a model, then deploys the API to kind. When it's done, the ports below can be used to access the specific services. FastAPI exposes a /docs page where you can try the endpoints easily instead of using curl.

| What | Where |
|---|---|
| API docs | http://localhost:8000/docs |
| MLflow | http://localhost:8080 |
| Airflow | http://localhost:4242 |
| Grafana | http://localhost:3000 (view without login) |
| Prometheus | http://localhost:9090 |
| Alertmanager | http://localhost:9093 |
| Mailpit (alert emails) | http://localhost:8025 |

**4. Try it.** My own recordings are in `tests/integration/data` (collected with phyphox):

```bash
D=tests/integration/data
curl -F accelerometer=@$D/probe_recording_0/Accelerometer.csv -F gyroscope=@$D/probe_recording_0/Gyroscope.csv localhost:8000/identify
curl -F accelerometer=@$D/enrollment_recording_0/Accelerometer.csv -F gyroscope=@$D/enrollment_recording_0/Gyroscope.csv localhost:8000/enroll/1
curl -F accelerometer=@$D/probe_recording_0/Accelerometer.csv -F gyroscope=@$D/probe_recording_0/Gyroscope.csv localhost:8000/identify
```

The first should return null, as it tries to identify an unknown subject. The second one should correctly enroll a subject, and the last should successfully identify it as 0.

If you want to try with your own phone: record with phyphox (export as CSV, comma separated, decimal point), then `uv run python scripts/split_phyphox.py <folder>` splits it into an enrollment part and probes. Reliable identification rests on at least 30-60 seconds of enrollment data.

Scan this in phyphox to load the experiment I used:

![phyphox experiment QR code](assets/experiment-qr.png)

**5. Stop.** `make cluster-down`

## Make targets

| Target | Does |
|---|---|
| `cluster-up` / `cluster-down` | everything up (compose + kind) / everything down |
| `up` / `down` | compose stack only, without the API (moved to kind cluster) |
| `train` | trigger the Airflow training DAG |
| `pod-restart` | restart the API pod so it loads the newest model |
| `seed` | enroll all WISDM subjects into `data/gallery` |
| `test` | unit tests with coverage  |
| `integration-test` | fresh compose, API tests, down |
| `request-identify` | fills the dashboard,  needs `PROBES_DIR` set and populated with `probe_*` folders |
| `format` / `format-check` | formatting with ruff |

Retraining is `make train`, wait for the DAG to finish in Airflow, then `make pod-restart`.

## Environments (DTAP)

The same image runs everywhere, only `configs/<env>.env` changes. Pick one by setting`ENV` like `make cluster-up ENV=prod` (default is `dev`). It's passed to the docker-compose services, the airflow dags, and also as a ConfigMap to the kubernetes pod.

| | `MODEL_ALIAS` | `MINIMUM_ACCURACY` |
|---|---|---|
| dev | champion | 0.5 |
| test | champion | 0.9 |
| acc | challenger | 0.9 |
| prod | champion | 0.9 |

In acc, training registers new models as `challenger`, so there's no risk of replacing a model used by prod.

`DATA_FRACTION` (1.0 everywhere) trains only on a subset of subjects. Not particularly useful for WISDM, but meant as a good principle, useful for faster dev runs on big datasets.

## Monitoring

Prometheus scrapes the API's `/metrics`. The Grafana dashboard has three rows:

- **System:** up/down, requests, status codes, identify latency.
- **Model:** model version and alias, gallery size, unknown rate, distance to the nearest centroid.
- **Data:** drift. From each live feature we get a zscore, based on the training mean and std (from the model's `StandardScaler`). The plot shows the median zscore per feature and the share of windows beyond 2 std.

Alerts (`infra/telemetry/alerts.yml`) go through Alertmanager to Mailpit. To see one:

1. `kubectl scale deployment/strideprint --replicas=0`
2. Wait a few sec and open Mailpit (http://localhost:8025): there's a new email for the alert `AppDown`

## Design choices (discussion)

- **Embedding + gallery instead of a classifier:** a classifier is tied to the people it trains on. Hence, a standard pattern in a lot of the biometric literature (e.g. Fisherfaces) is to keep a gallery of subjects. Enrollments don't need retraining and identification is via a simple distance comparison.
- **The gallery stores recordings, not embeddings**. Centroids are recomputed when a model is loaded, this decouples the gallery from the specific model version.
- **Data pipeline is shared by training and serving:** the preprocessing and feature extraction uses the same functions in both training and API, run by Spark (`applyInPandas`, spark docs describe it as a standard pattern for time-series data).
- **API in Kubernetes.** If the api crashes the , the gallery is on a PersistentVolume, and a new model can be picked up by restarting the pod.
- **Drift metrics without a Pushgateway:** the training statistics are in the model's scaler, so the API computes z-scores per request and Prometheus just scrapes them.
- **Atomic gallery writes:** files are written to a temp file first, so if a pod happens to crash while writing the original file is intact

## What I'd implement next

- **One API replica.** Each pod keeps the gallery in memory, so a second replica wouldn't see enrollments made on the first. This could be solved with a shared database, and pods refreshing their centroids.
- **Little verification on the quality of enrollment**. Another model could be trained to identify if the recording is indeed of a person _walking_, and reject other types of recordings. This however was out of scope for this project.
