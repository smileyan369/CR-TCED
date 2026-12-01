# CR-TCED experimental data

Supporting results for *Conditional Risk Routing and Temporally Complementary Expert Distillation for Human Motion Prediction*.

[Training code and instructions](training/README.md) cover the fusion teacher, the student, and balanced distillation on Human3.6M and GRAB, along with GRAB preprocessing.

## Find a result

| Manuscript item | Data |
|---|---|
| Tables 1–4 | [Reported tables in CSV format](manuscript-tables/), at manuscript precision. Tables 1–3 use Human3.6M. Table 4 uses GRAB. |
| Table 1 and Figure 5 | [Model size and prediction error](manuscript-tables/01-h36m-models.csv). The [dual-stream comparison](h36m/dual-stream-comparison.csv) identifies the configuration selected on S11. |
| Table 2 and Figure 4 | [Teacher fusion errors](h36m/teacher-fusion.csv), [weight definitions](h36m/teacher-rule-definitions.json), [expert curves](figure-data/fig04-expert-curves.csv) and [action-level differences](figure-data/fig04-action-differences.csv). Positive differences indicate lower SMCE error. The error archive includes additional fusion controls. |
| Table 3 and Figure 8 | [Student supervision results](h36m/student-supervision.csv), [gain by frame and action](figure-data/fig08-student-gain.json) and the [S11 normalization reference](protocol/s11-zero-velocity-reference.csv). |
| Figure 6 | [Single-sample timing trials](latency/dual-stream-samples.csv) and [benchmark settings and medians](latency/dual-stream-summary.json). Eager execution and CUDA Graph timings are labeled separately. |
| Figure 9 | [Fusion teacher, expert and student timing and parameter counts](figure-data/fig09-deployment.json). |
| Additional validation experiments | [Risk coefficient and distillation boundary sweeps](sensitivity/), evaluated on S11. In the boundary sweep, K denotes the number of early frames used in training. All settings are evaluated on the same first 25 and last 75 frames. |

## Recompute the final student result

[Protocol](protocol/h36m.json) and [test-window indices](protocol/s5-windows.csv). The archive contains millimeter errors for 3,840 S5 test windows and 100 future frames sampled at 25 Hz. Windows are rows and forecast frames are columns. The first column corresponds to 40 ms. The 80, 400, 1,000, 2,000 and 4,000 ms results use zero-based columns 1, 9, 24, 49 and 99.

Run this from the repository root with Python and NumPy:

```python
import numpy as np

with np.load("h36m/student-errors.npz") as data:
    frame_error = data["error_mm"].mean(axis=0, dtype=np.float64)
reference = np.loadtxt("protocol/s11-zero-velocity-reference.csv",
                       delimiter=",", skiprows=1, usecols=1)
print(f"Mean MPJPE: {frame_error.mean():.3f} mm")  # 132.117
print(f"Q: {(frame_error / reference).mean():.5f}")  # 0.95036
```

The teacher error archive uses the same window order. Its method arrays contain per-window, per-frame MPJPE. The action labels identify the 15 test actions. The validation sweep archive contains aggregated error measurements and index metadata.

## Dataset access

Download the source data from the providers under their respective terms.

| Resource | Access |
|---|---|
| Human3.6M | [Official dataset](https://vision.imar.ro/human3.6m/description.php) and [siMLPe data preparation instructions for the TXT layout](https://github.com/dulucas/siMLPe#data-preparation) |
| GRAB | [Official dataset](https://grab.is.tue.mpg.de/) |
| SMPL-X, used to preprocess GRAB | [Official model access](https://smpl-x.is.tue.mpg.de/) |
