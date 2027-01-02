# Deployment feasibility

## Measurement setup

- Model: Model A v3 ratio median, CPU.
- CPU: Intel64 Family 6 Model 140 Stepping 1, GenuineIntel.
- PyTorch threads: 4.
- One training-site image was used as an unreported warm-up.
- SAM mask stage: 10 measured training-site images, with fresh automatic masks.
- Image/depth loading, feature computation, and ratio prediction: 50 measured training-site images. Feature and ratio stages used existing training-only `masks_v3` masks; SAM was not rerun for these stages.
- No test-site image, mask, label, or prediction was used for this measurement.

## Per-stage latency

| Stage | Measured images | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| SAM mask (image embedding + mask selection) | 10 | 16,703.54 | 20,281.77 |
| Image and depth load | 50 | 32.91 | 53.01 |
| Feature computation | 50 | 2.67 | 5.45 |
| Ratio prediction | 50 | 1.24 | 2.50 |

The 10-image SAM measurement observed a median of 16.70 seconds and p95 of 20.28 seconds per image on this CPU. It did not measure phone hardware performance or ARCore depth-capture latency.

## Model size

- SAM ViT-B checkpoint: 375.042383 MB (375,042,383 bytes).
- Ratio estimator constant: 8 bytes (0.000008 MB).
- Combined checkpoint and estimator: 375.042391 MB.

The estimator is a scalar ratio, not a separate learned weight file. Detailed raw measurements are in the local, untracked `experiments/deployment/measurements.json`.
