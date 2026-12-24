# EdgeAssist-Robotics

A low-cost assistive-robotics research prototype bringing together ideas from the earlier caregiver-tracking, eye-gaze, and UDP experiments.

> **Safety and status:** This repository is an early prototype, not a medical device or wheelchair controller. It does not issue movement commands, connect to actuators, or establish clinical or caregiver-tracking performance. Its UDP helper is restricted to loopback and carries observation data only. Do not use it to control a wheelchair or other device.

## Current scope

The earlier repositories contain separate YOLOv8 person-detection and MediaPipe Face Mesh eye-landmark experiments. They are not yet integrated here. This initial consolidation provides a validated observation-message format and a loopback-only UDP telemetry helper as a safe boundary for future bench work. The repository includes no personal or patient records; running the optional gaze demo can create local gaze/yaw measurements in user-selected output files, which are never transmitted.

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

## Head-pose-compensated gaze demo

The optional webcam demo estimates head yaw/pitch, normalizes both iris positions
in the same image direction, applies a configurable linear yaw correction, and
logs gaze observations to CSV. It requires OpenCV, MediaPipe, and NumPy:

```bash
python -m pip install opencv-python mediapipe numpy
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

Run the standard-library tests with:

```bash
python -m unittest discover -s tests
```

## Planned work

- Integrate YOLOv8 caregiver detection and MediaPipe Face Mesh gaze estimation as observation-only modules.
- Validate calibration, data handling, latency measurement, and failure cases.
- Evaluate only in a controlled bench environment before considering any real-world use.

Any future actuator interface would require a separately reviewed safety architecture, independent validation, and appropriate professional oversight; it is intentionally out of scope here.

## Source experiments

This consolidation draws on ideas in [iris_elite_master](https://github.com/sangameshsk3712/iris_elite_master), [neuro_gaze](https://github.com/sangameshsk3712/neuro_gaze), [assistant_master.py](https://github.com/sangameshsk3712/assistant_master.py), and related tracking experiments. Those repositories remain unchanged and have not been archived.
