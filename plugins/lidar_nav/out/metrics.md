# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-13 15:29:29
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench.py --dataset all`

## clean

- map points: 17088
- coverage: 1.00 (observed 10/10)
- detections: 11, one-to-one matched: 10
- missed: []
- false alarms: 1
- over-segmented truth: ['table', 'chair-2']
- under-segmented clusters: 2
- class accuracy: 1.0 (10/10)
- centre error (m): mean 0.195 / median 0.119 / p90 0.409 / max 0.574
- |L error| (m): mean 0.097 / median 0.069 / p90 0.149 / max 0.396
- |W error| (m): mean 0.187 / median 0.124 / p90 0.394 / max 0.669
- |H error| (m): mean 0.139 / median 0.125 / p90 0.220 / max 0.220
- |yaw error| reliable (deg): mean 6.734 / median 1.608 / p90 16.651 / max 23.000
- timing: 11.19 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 1 | 0 | 0 | 0 |
| chair | 0 | 2 | 0 | 0 |
| table | 0 | 0 | 1 | 0 |
| other | 0 | 0 | 0 | 6 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| chair-2 | chair | chair/- | 122 | 0.028 | -0.27 | +0.04/-0.01/-0.10 |
| person | person | other/plant | 300 | 0.055 | -1.84 | -0.06/+0.01/-0.22 |
| cabinet | cabinet | other/cabinet | 961 | 0.081 | 0.72 | -0.02/-0.12/-0.19 |
| plant | plant | other/plant | 175 | 0.108 | -0.14 | -0.10/-0.11/-0.10 |
| trash | trash | other/trash | 93 | 0.116 | -43.93 | +0.07/-0.04/-0.16 |
| box | box | cube/- | 68 | 0.122 | 44.59 | +0.12/-0.13/-0.10 |
| chair-1 | chair | chair/- | 38 | 0.197 | -0.08 | +0.03/-0.36/-0.09 |
| fridge | fridge | other/cabinet | 505 | 0.281 | -37.78 | +0.07/-0.29/-0.15 |
| sofa | sofa | other/sofa | 335 | 0.391 | 23.0 | +0.07/-0.13/-0.22 |
| table | table | table/- | 90 | 0.574 | -1.38 | -0.40/-0.67/-0.06 |

ablation wall-removal off: clusters 10, matched 7, FA 1, over 2, centre median 0.122 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 13 | 10 | 10 | 0.119 | 1 | 2 | 2 |
| 0.08 | 5 | 15 | 10 | 10 | 0.119 | 3 | 3 | 3 |
| 0.08 | 10 | 16 | 10 | 8 | 0.191 | 4 | 3 | 4 |
| 0.1 | 3 | 13 | 10 | 10 | 0.119 | 1 | 2 | 2 |
| 0.1 | 5 | 15 | 10 | 10 | 0.119 | 3 | 3 | 3 |
| 0.1 | 10 | 16 | 10 | 8 | 0.155 | 4 | 3 | 3 |
| 0.12 | 3 | 13 | 10 | 10 | 0.119 | 1 | 2 | 2 |
| 0.12 | 5 | 13 | 10 | 10 | 0.119 | 1 | 2 | 2 |
| 0.12 | 10 | 15 | 10 | 10 | 0.119 | 3 | 3 | 3 |
| 0.15 | 3 | 12 | 10 | 8 | 0.119 | 0 | 1 | 1 |
| 0.15 | 5 | 12 | 10 | 8 | 0.119 | 0 | 1 | 1 |
| 0.15 | 10 | 13 | 10 | 8 | 0.133 | 1 | 2 | 2 |
| 0.2 | 3 | 12 | 10 | 8 | 0.159 | 0 | 1 | 1 |
| 0.2 | 5 | 12 | 10 | 8 | 0.159 | 0 | 1 | 1 |
| 0.2 | 10 | 12 | 10 | 8 | 0.115 | 0 | 1 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 1.61 / max 44.59 deg
- PCA |yaw err|: median 17.59 / max 44.88 deg
- minAreaRect |L err| median 0.069 m; PCA |L err| median 0.058 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| chair-2 | 0.27 | 21.18 | +0.04/-0.01 | +0.14/-0.02 |
| person | 1.84 | 14.01 | -0.06/+0.01 | -0.05/+0.00 |
| cabinet | 0.72 | 3.76 | -0.02/-0.12 | -0.00/-0.12 |
| plant | 0.14 | 23.8 | -0.10/-0.11 | +0.01/-0.12 |
| trash | 43.93 | 44.85 | +0.07/-0.04 | +0.07/-0.04 |
| box | 44.59 | 44.88 | +0.12/-0.13 | +0.12/-0.13 |
| chair-1 | 0.08 | 1.16 | +0.03/-0.36 | +0.03/-0.35 |
| fridge | 37.78 | 32.71 | +0.07/-0.29 | +0.06/-0.26 |
| sofa | 23.0 | 6.17 | +0.07/-0.13 | +0.03/-0.15 |
| table | 1.38 | 0.68 | -0.40/-0.67 | -0.40/-0.67 |

## drift

- map points: 21126
- coverage: 1.00 (observed 10/10)
- detections: 12, one-to-one matched: 8
- missed: ['plant']
- false alarms: 4
- over-segmented truth: ['table']
- under-segmented clusters: 1
- class accuracy: 0.625 (5/8)
- centre error (m): mean 0.379 / median 0.339 / p90 0.635 / max 0.649
- |L error| (m): mean 0.236 / median 0.204 / p90 0.415 / max 0.499
- |W error| (m): mean 0.329 / median 0.330 / p90 0.544 / max 0.567
- |H error| (m): mean 0.140 / median 0.130 / p90 0.235 / max 0.270
- |yaw error| reliable (deg): mean 10.384 / median 12.188 / p90 17.060 / max 18.277
- timing: 18.69 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 1 |
| chair | 0 | 1 | 1 | 0 |
| table | 0 | 0 | 0 | 1 |
| other | 0 | 0 | 0 | 4 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| person | person | other/plant | 353 | 0.119 | -18.28 | +0.14/+0.07/-0.27 |
| box | box | other/trash | 75 | 0.221 | -34.48 | +0.21/-0.07/-0.10 |
| trash | trash | other/trash | 126 | 0.234 | -28.07 | +0.38/+0.26/-0.16 |
| chair-1 | chair | chair/- | 15 | 0.315 | 28.95 | -0.33/-0.40/-0.10 |
| chair-2 | chair | table/- | 216 | 0.363 | 7.92 | +0.50/+0.23/-0.05 |
| fridge | fridge | other/person | 262 | 0.505 | 2.23 | -0.20/-0.50/-0.16 |
| table | table | other/trash | 84 | 0.629 | -0.69 | -0.13/-0.57/-0.06 |
| sofa | sofa | other/sofa | 352 | 0.649 | -12.19 | +0.01/-0.54/-0.22 |

ablation wall-removal off: clusters 9, matched 4, FA 0, over 1, centre median 0.326 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 33 | 8 | 5 | 0.347 | 3 | 2 | 3 |
| 0.08 | 5 | 31 | 8 | 5 | 0.346 | 3 | 2 | 3 |
| 0.08 | 10 | 29 | 9 | 6 | 0.425 | 7 | 5 | 5 |
| 0.1 | 3 | 34 | 8 | 7 | 0.365 | 3 | 2 | 2 |
| 0.1 | 5 | 35 | 8 | 6 | 0.365 | 3 | 2 | 2 |
| 0.1 | 10 | 28 | 8 | 7 | 0.365 | 4 | 3 | 4 |
| 0.12 | 3 | 28 | 7 | 4 | 0.315 | 5 | 1 | 1 |
| 0.12 | 5 | 29 | 8 | 5 | 0.339 | 4 | 1 | 1 |
| 0.12 | 10 | 28 | 8 | 6 | 0.340 | 2 | 2 | 2 |
| 0.15 | 3 | 25 | 8 | 5 | 0.281 | 6 | 3 | 1 |
| 0.15 | 5 | 26 | 9 | 6 | 0.315 | 5 | 3 | 1 |
| 0.15 | 10 | 25 | 9 | 6 | 0.315 | 5 | 3 | 1 |
| 0.2 | 3 | 20 | 8 | 5 | 0.280 | 4 | 2 | 0 |
| 0.2 | 5 | 20 | 8 | 5 | 0.280 | 4 | 2 | 0 |
| 0.2 | 10 | 21 | 8 | 5 | 0.280 | 5 | 2 | 0 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 15.23 / max 34.48 deg
- PCA |yaw err|: median 17.16 / max 39.25 deg
- minAreaRect |L err| median 0.204 m; PCA |L err| median 0.217 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| person | 18.28 | 25.96 | +0.14/+0.07 | +0.14/+0.04 |
| box | 34.48 | 39.25 | +0.21/-0.07 | +0.23/-0.10 |
| trash | 28.07 | 4.38 | +0.38/+0.26 | +0.31/+0.31 |
| chair-1 | 28.95 | 36.96 | -0.33/-0.40 | -0.32/-0.39 |
| chair-2 | 7.92 | 24.71 | +0.50/+0.23 | +0.42/+0.37 |
| fridge | 2.23 | 9.6 | -0.20/-0.50 | -0.20/-0.48 |
| table | 0.69 | 7.72 | -0.13/-0.57 | -0.12/-0.65 |
| sofa | 12.19 | 6.54 | +0.01/-0.54 | +0.02/-0.65 |

