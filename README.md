# EdgeAssist-Robotics

A low-cost assistive-robotics research prototype bringing together ideas from the earlier caregiver-tracking, eye-gaze, and UDP experiments.

> **Safety and status:** This repository is an early prototype, not a medical device or wheelchair controller. It does not issue movement commands, connect to actuators, or establish clinical or caregiver-tracking performance. Its UDP helper is restricted to loopback and carries observation data only. Do not use it to control a wheelchair or other device.

## Current scope

This repository combines the earlier YOLOv8 person-detection and MediaPipe Face Mesh gaze experiments as observation-only bench modules. The unified runner sends validated observations to loopback UDP only. The repository includes no personal or patient records; local runs may create gaze/yaw and detection CSV measurements, which are never transmitted as files.

The `₹10,000` figure is a design target from the source experiments, not a verified bill of materials for an integrated system. Detection accuracy, gaze calibration, latency, reliability, accessibility, and safety have not been independently evaluated.

## Telemetry starter

`edgeassist.telemetry.Observation` encodes a timestamp, caregiver-presence observation, optional normalized image center, and gaze estimate. The schema deliberately contains no navigation or actuator command field. `send_loopback()` only accepts a loopback IP address.

```python
from edgeassist.telemetry import Observation, send_loopback

observation = Observation(
    timestamp_ms=1_000,
    caregiver_present=True,
    caregiver_center=(0.5, 0.4),
    gaze="center",
)
send_loopback(observation)
```

## Install and run

Use Python 3.10-3.12. Install the pinned runtime dependencies:

```bash
python -m pip install -r requirements.txt
```

The runner works with CPU inference; on some platforms, the standard PyTorch
wheels may also install unused accelerator libraries.

The standalone gaze demo estimates head yaw/pitch, applies the optional
per-camera calibration, and logs gaze observations locally:

```bash
python -m edgeassist.gaze
```

The yaw gain, gaze thresholds, and camera matrix are starting assumptions and
require camera-specific calibration; this demo is not a validated gaze tracker.
`left` and `right` are image-relative labels. The demo only displays and logs
`left`, `center`, `right`, or `unknown`; it sends no UDP packets and does not
issue movement or actuator commands.

### Optional per-camera calibration

Record labeled gaze/yaw measurements (no image or video is saved). The samples
and profile are biometric-like personal data; keep them local and do not share
or commit them without consent. Press `1`
while looking image-left, `2` at center, and `3` image-right; collect several
samples for each target while varying head pose:

```bash
python -m edgeassist.gaze --record-calibration gaze_samples.csv
```

Fit and save a versioned profile, then use it for later runs:

```bash
python -m edgeassist.gaze --fit-calibration-csv gaze_samples.csv \
  --calibration-profile gaze_calibration.json
python -m edgeassist.gaze --calibration-profile gaze_calibration.json
```

The fit requires samples across all three targets and enough variation in both
gaze and head pose; it reports an error rather than saving an underdetermined
profile. It reports both training RMSE and leave-one-out validation RMSE so
poor generalization is visible. The profile stores coefficients, thresholds,
sample count, and fit errors, not the raw calibration samples. Calibration
remains experimental and does not establish accuracy or safety for
assistive-device control.

## Unified bench runner

The bench runner combines YOLO person detection and gaze estimation, logs
latency/FPS and detector confidence, and emits an `Observation` datagram to
`127.0.0.1:5050` at 10 Hz:

```bash
python -m edgeassist.main
```

Use `--help` to select the camera, model, confidence threshold, log path, UDP
port/rate, or calibration profile. The YOLO model weights are downloaded by
Ultralytics on first use. The `caregiver_present` field currently reflects
visible `person` detection; YOLO does not identify whether that person is
actually a caregiver. No movement commands or actuator interfaces are present.

Run the standard-library tests with:

```bash
python -m unittest discover -s tests
```

## Evaluation status

Calibration, data handling, latency measurement, and failure cases still need
independent evaluation in a controlled bench environment before considering any
real-world use.

Any future actuator interface would require a separately reviewed safety architecture, independent validation, and appropriate professional oversight; it is intentionally out of scope here.

## Source experiments

This consolidation draws on ideas in [iris_elite_master](https://github.com/sangameshsk3712/iris_elite_master), [neuro_gaze](https://github.com/sangameshsk3712/neuro_gaze), [assistant_master.py](https://github.com/sangameshsk3712/assistant_master.py), and related tracking experiments. Those repositories remain unchanged and have not been archived.
