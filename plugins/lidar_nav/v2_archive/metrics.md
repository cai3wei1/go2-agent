# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-13 16:39:23
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench.py --dataset all --recapture`

## clean

- map points: 26929
- coverage: 1.00 (observed 10/10)
- detections: 11, one-to-one matched: 9
- missed: []
- false alarms: 2
- over-segmented truth: ['table', 'chair-1']
- under-segmented clusters: 1
- class accuracy: 0.889 (8/9)
- centre error (m): mean 0.155 / median 0.103 / p90 0.268 / max 0.552
- |L error| (m): mean 0.119 / median 0.056 / p90 0.320 / max 0.395
- |W error| (m): mean 0.191 / median 0.115 / p90 0.414 / max 0.629
- |H error| (m): mean 0.093 / median 0.100 / p90 0.146 / max 0.170
- |yaw error| reliable (deg): mean 0.948 / median 0.435 / p90 1.906 / max 2.274
- timing: 17.41 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 1 | 0 | 0 | 0 |
| chair | 0 | 1 | 0 | 1 |
| table | 0 | 0 | 1 | 0 |
| other | 0 | 0 | 0 | 5 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| trash | trash | other/trash | 163 | 0.045 | -0.81 | +0.01/+0.03/-0.06 |
| person | person | other/plant | 442 | 0.055 | -2.27 | -0.06/+0.01/-0.17 |
| cabinet | cabinet | other/cabinet | 1323 | 0.077 | 0.13 | -0.02/-0.12/-0.14 |
| plant | plant | other/plant | 293 | 0.083 | -0.24 | -0.09/-0.06/-0.10 |
| chair-2 | chair | other/plant | 332 | 0.103 | -0.22 | +0.30/+0.24/-0.10 |
| fridge | fridge | other/cabinet | 718 | 0.137 | -0.24 | -0.05/-0.20/-0.10 |
| box | box | cube/- | 146 | 0.148 | -43.94 | +0.14/-0.09/-0.05 |
| chair-1 | chair | chair/- | 58 | 0.198 | 0.32 | -0.01/-0.36/-0.06 |
| table | table | table/- | 136 | 0.552 | 0.43 | -0.40/-0.63/-0.06 |

ablation wall-removal off: clusters 10, matched 7, FA 1, over 2, centre median 0.148 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 12 | 9 | 8 | 0.103 | 3 | 3 | 1 |
| 0.08 | 5 | 12 | 9 | 8 | 0.103 | 3 | 3 | 1 |
| 0.08 | 10 | 13 | 9 | 9 | 0.137 | 4 | 3 | 2 |
| 0.1 | 3 | 12 | 9 | 8 | 0.083 | 2 | 2 | 1 |
| 0.1 | 5 | 11 | 9 | 8 | 0.103 | 2 | 2 | 1 |
| 0.1 | 10 | 12 | 9 | 8 | 0.104 | 3 | 3 | 1 |
| 0.12 | 3 | 13 | 9 | 7 | 0.083 | 3 | 2 | 1 |
| 0.12 | 5 | 11 | 9 | 8 | 0.103 | 2 | 2 | 1 |
| 0.12 | 10 | 11 | 9 | 8 | 0.103 | 2 | 2 | 1 |
| 0.15 | 3 | 12 | 9 | 7 | 0.083 | 2 | 2 | 1 |
| 0.15 | 5 | 12 | 9 | 7 | 0.083 | 2 | 2 | 1 |
| 0.15 | 10 | 12 | 9 | 7 | 0.103 | 2 | 2 | 1 |
| 0.2 | 3 | 11 | 8 | 7 | 0.080 | 2 | 1 | 1 |
| 0.2 | 5 | 11 | 8 | 7 | 0.080 | 2 | 1 | 1 |
| 0.2 | 10 | 12 | 9 | 7 | 0.083 | 2 | 2 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 0.32 / max 43.94 deg
- PCA |yaw err|: median 15.96 / max 42.54 deg
- minAreaRect |L err| median 0.056 m; PCA |L err| median 0.051 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| trash | 0.81 | 42.54 | +0.01/+0.03 | +0.07/-0.10 |
| person | 2.27 | 15.96 | -0.06/+0.01 | -0.05/+0.02 |
| cabinet | 0.13 | 4.0 | -0.02/-0.12 | -0.00/-0.07 |
| plant | 0.24 | 32.95 | -0.09/-0.06 | +0.03/-0.14 |
| chair-2 | 0.22 | 9.97 | +0.30/+0.24 | +0.31/+0.25 |
| fridge | 0.24 | 30.65 | -0.05/-0.20 | +0.04/-0.29 |
| box | 43.94 | 42.2 | +0.14/-0.09 | +0.14/-0.09 |
| chair-1 | 0.32 | 0.5 | -0.01/-0.36 | -0.01/-0.36 |
| table | 0.43 | 0.54 | -0.40/-0.63 | -0.40/-0.64 |

## drift

- map points: 36956
- coverage: 1.00 (observed 10/10)
- detections: 10, one-to-one matched: 7
- missed: ['sofa', 'chair-2', 'plant']
- false alarms: 3
- over-segmented truth: ['fridge']
- under-segmented clusters: 0
- class accuracy: 0.857 (6/7)
- centre error (m): mean 0.256 / median 0.220 / p90 0.341 / max 0.492
- |L error| (m): mean 0.303 / median 0.325 / p90 0.470 / max 0.557
- |W error| (m): mean 0.246 / median 0.261 / p90 0.401 / max 0.488
- |H error| (m): mean 0.134 / median 0.130 / p90 0.218 / max 0.290
- |yaw error| reliable (deg): mean 12.054 / median 8.513 / p90 23.757 / max 27.568
- timing: 31.79 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 1 | 0 | 0 | 0 |
| chair | 0 | 1 | 0 | 0 |
| table | 0 | 0 | 0 | 1 |
| other | 0 | 0 | 0 | 4 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| cabinet | cabinet | other/plant | 260 | 0.198 | -8.51 | -0.26/-0.27/-0.29 |
| chair-1 | chair | chair/- | 31 | 0.198 | -2.78 | +0.07/-0.26/-0.13 |
| box | box | cube/- | 216 | 0.216 | -25.79 | +0.12/-0.02/-0.05 |
| trash | trash | other/trash | 284 | 0.22 | -27.46 | +0.41/+0.24/+0.09 |
| person | person | other/cabinet | 649 | 0.228 | -27.57 | +0.37/+0.10/-0.17 |
| fridge | fridge | other/person | 133 | 0.24 | -42.11 | -0.33/-0.49/-0.15 |
| table | table | other/sofa | 209 | 0.492 | -0.08 | +0.56/-0.34/-0.06 |

ablation wall-removal off: clusters 9, matched 2, FA 0, over 0, centre median 0.237 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 53 | 9 | 7 | 0.340 | 3 | 3 | 2 |
| 0.08 | 5 | 53 | 9 | 7 | 0.340 | 3 | 3 | 2 |
| 0.08 | 10 | 56 | 8 | 5 | 0.235 | 6 | 2 | 5 |
| 0.1 | 3 | 55 | 10 | 7 | 0.298 | 2 | 3 | 1 |
| 0.1 | 5 | 54 | 9 | 6 | 0.340 | 2 | 3 | 1 |
| 0.1 | 10 | 58 | 9 | 7 | 0.340 | 3 | 4 | 2 |
| 0.12 | 3 | 36 | 7 | 6 | 0.220 | 3 | 1 | 0 |
| 0.12 | 5 | 36 | 7 | 6 | 0.220 | 3 | 1 | 0 |
| 0.12 | 10 | 38 | 7 | 6 | 0.220 | 5 | 3 | 1 |
| 0.15 | 3 | 34 | 7 | 6 | 0.220 | 2 | 1 | 0 |
| 0.15 | 5 | 34 | 7 | 6 | 0.220 | 2 | 1 | 0 |
| 0.15 | 10 | 36 | 7 | 6 | 0.220 | 4 | 3 | 1 |
| 0.2 | 3 | 25 | 5 | 4 | 0.216 | 1 | 0 | 0 |
| 0.2 | 5 | 25 | 5 | 4 | 0.216 | 1 | 0 | 0 |
| 0.2 | 10 | 27 | 7 | 5 | 0.216 | 1 | 0 | 0 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 25.79 / max 42.11 deg
- PCA |yaw err|: median 12.94 / max 39.55 deg
- minAreaRect |L err| median 0.325 m; PCA |L err| median 0.323 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| cabinet | 8.51 | 3.14 | -0.26/-0.27 | -0.26/-0.27 |
| chair-1 | 2.78 | 4.65 | +0.07/-0.26 | +0.07/-0.25 |
| box | 25.79 | 34.28 | +0.12/-0.02 | +0.19/-0.06 |
| trash | 27.46 | 12.94 | +0.41/+0.24 | +0.40/+0.31 |
| person | 27.57 | 31.61 | +0.37/+0.10 | +0.39/+0.07 |
| fridge | 42.11 | 39.54 | -0.33/-0.49 | -0.32/-0.48 |
| table | 0.08 | 2.24 | +0.56/-0.34 | +0.56/-0.34 |

