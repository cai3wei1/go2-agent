# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-13 17:07:59
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench.py --dataset all`

## clean

- map points: 16560
- coverage: 1.00 (observed 10/10)
- detections: 11, one-to-one matched: 10
- missed: []
- false alarms: 1
- over-segmented truth: ['table', 'chair-2']
- under-segmented clusters: 2
- class accuracy: 0.8 (8/10)
- centre error (m): mean 0.196 / median 0.174 / p90 0.303 / max 0.542
- |L error| (m): mean 0.154 / median 0.095 / p90 0.279 / max 0.590
- |W error| (m): mean 0.214 / median 0.192 / p90 0.369 / max 0.414
- |H error| (m): mean 0.314 / median 0.186 / p90 0.841 / max 0.850
- |yaw error| reliable (deg): mean 2.799 / median 0.841 / p90 6.837 / max 9.354
- timing: 10.75 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 1 | 0 | 0 | 0 |
| chair | 0 | 2 | 0 | 0 |
| table | 0 | 1 | 0 | 0 |
| other | 0 | 1 | 0 | 5 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| person | person | other/plant | 125 | 0.006 | -0.96 | -0.24/-0.04/-0.44 |
| cabinet | cabinet | other/plant | 417 | 0.081 | 0.72 | -0.02/-0.12/-0.84 |
| trash | trash | other/trash | 141 | 0.121 | -44.19 | +0.07/-0.10/-0.06 |
| chair-2 | chair | chair/- | 145 | 0.133 | 4.84 | +0.23/+0.20/-0.20 |
| box | box | cube/- | 140 | 0.157 | 44.69 | +0.14/-0.13/-0.05 |
| plant | plant | chair/- | 100 | 0.19 | 41.18 | +0.04/-0.19/-0.30 |
| chair-1 | chair | chair/- | 25 | 0.197 | -0.07 | -0.01/-0.36/-0.17 |
| sofa | sofa | other/sofa | 441 | 0.26 | -0.16 | +0.12/-0.41/-0.07 |
| fridge | fridge | other/plant | 218 | 0.277 | -37.8 | +0.07/-0.30/-0.85 |
| table | table | chair/- | 48 | 0.542 | 9.35 | -0.59/-0.29/-0.15 |

ablation wall-removal off: clusters 15, matched 7, FA 1, over 2, centre median 0.197 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 13 | 9 | 6 | 0.157 | 3 | 2 | 4 |
| 0.08 | 5 | 13 | 9 | 6 | 0.154 | 4 | 2 | 4 |
| 0.08 | 10 | 14 | 9 | 4 | 0.161 | 5 | 2 | 4 |
| 0.1 | 3 | 16 | 10 | 8 | 0.174 | 2 | 2 | 3 |
| 0.1 | 5 | 15 | 10 | 8 | 0.174 | 2 | 2 | 3 |
| 0.1 | 10 | 15 | 9 | 6 | 0.153 | 6 | 3 | 3 |
| 0.12 | 3 | 14 | 10 | 8 | 0.174 | 0 | 1 | 1 |
| 0.12 | 5 | 15 | 10 | 8 | 0.174 | 1 | 2 | 2 |
| 0.12 | 10 | 12 | 9 | 7 | 0.121 | 2 | 2 | 3 |
| 0.15 | 3 | 16 | 10 | 8 | 0.174 | 1 | 2 | 1 |
| 0.15 | 5 | 16 | 10 | 8 | 0.174 | 1 | 2 | 1 |
| 0.15 | 10 | 16 | 10 | 8 | 0.174 | 2 | 2 | 3 |
| 0.2 | 3 | 16 | 10 | 7 | 0.193 | 1 | 2 | 1 |
| 0.2 | 5 | 16 | 10 | 7 | 0.193 | 1 | 2 | 1 |
| 0.2 | 10 | 15 | 10 | 7 | 0.174 | 0 | 1 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 7.10 / max 44.69 deg
- PCA |yaw err|: median 23.48 / max 44.79 deg
- minAreaRect |L err| median 0.095 m; PCA |L err| median 0.098 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| person | 0.96 | 23.84 | -0.24/-0.04 | -0.20/+0.01 |
| cabinet | 0.72 | 2.95 | -0.02/-0.12 | -0.01/-0.12 |
| trash | 44.19 | 44.79 | +0.07/-0.10 | +0.07/-0.10 |
| chair-2 | 4.84 | 23.12 | +0.23/+0.20 | +0.41/+0.10 |
| box | 44.69 | 39.02 | +0.14/-0.13 | +0.13/-0.12 |
| plant | 41.18 | 41.13 | +0.04/-0.19 | +0.05/-0.19 |
| chair-1 | 0.07 | 2.29 | -0.01/-0.36 | -0.01/-0.36 |
| sofa | 0.16 | 3.98 | +0.12/-0.41 | +0.12/-0.41 |
| fridge | 37.8 | 38.73 | +0.07/-0.30 | +0.07/-0.29 |
| table | 9.35 | 7.05 | -0.59/-0.29 | -0.66/-0.29 |

## drift

- map points: 17937
- coverage: 1.00 (observed 10/10)
- detections: 24, one-to-one matched: 5
- missed: ['cabinet', 'fridge']
- false alarms: 19
- over-segmented truth: ['sofa', 'table', 'chair-2']
- under-segmented clusters: 2
- class accuracy: 0.8 (4/5)
- centre error (m): mean 0.333 / median 0.285 / p90 0.524 / max 0.631
- |L error| (m): mean 0.571 / median 0.790 / p90 0.843 / max 0.866
- |W error| (m): mean 0.216 / median 0.189 / p90 0.384 / max 0.430
- |H error| (m): mean 0.254 / median 0.208 / p90 0.488 / max 0.500
- |yaw error| reliable (deg): mean 28.757 / median 28.757 / p90 28.757 / max 28.757
- timing: 24.78 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 1 |
| chair | 0 | 1 | 0 | 0 |
| table | 0 | 0 | 0 | 0 |
| other | 0 | 0 | 0 | 3 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| trash | trash | other/sofa | 195 | 0.169 | 5.84 | +0.87/+0.32/+0.04 |
| person | person | other/plant | 137 | 0.218 | -28.76 | +0.22/+0.01/-0.47 |
| plant | plant | other/cabinet | 366 | 0.285 | 31.82 | +0.81/+0.43/+0.50 |
| box | box | other/sofa | 243 | 0.364 | 28.95 | +0.79/+0.19/+0.05 |
| chair-2 | chair | chair/- | 59 | 0.631 | -42.94 | +0.17/+0.14/-0.21 |

ablation wall-removal off: clusters 19, matched 3, FA 11, over 2, centre median 0.218 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 31 | 8 | 4 | 0.400 | 21 | 2 | 1 |
| 0.08 | 5 | 33 | 8 | 6 | 0.406 | 23 | 4 | 2 |
| 0.08 | 10 | 32 | 8 | 6 | 0.302 | 22 | 5 | 3 |
| 0.1 | 3 | 33 | 8 | 5 | 0.278 | 23 | 4 | 5 |
| 0.1 | 5 | 34 | 8 | 6 | 0.338 | 23 | 4 | 6 |
| 0.1 | 10 | 35 | 10 | 8 | 0.426 | 19 | 5 | 3 |
| 0.12 | 3 | 26 | 5 | 4 | 0.285 | 13 | 3 | 2 |
| 0.12 | 5 | 30 | 5 | 4 | 0.285 | 19 | 3 | 2 |
| 0.12 | 10 | 27 | 8 | 5 | 0.297 | 15 | 4 | 4 |
| 0.15 | 3 | 23 | 6 | 3 | 0.340 | 11 | 1 | 1 |
| 0.15 | 5 | 26 | 5 | 3 | 0.317 | 16 | 1 | 1 |
| 0.15 | 10 | 27 | 5 | 3 | 0.274 | 17 | 2 | 1 |
| 0.2 | 3 | 17 | 4 | 2 | 0.333 | 8 | 0 | 1 |
| 0.2 | 5 | 17 | 4 | 2 | 0.333 | 8 | 0 | 1 |
| 0.2 | 10 | 23 | 5 | 3 | 0.301 | 13 | 0 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 28.95 / max 42.94 deg
- PCA |yaw err|: median 23.78 / max 40.05 deg
- minAreaRect |L err| median 0.790 m; PCA |L err| median 0.758 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| trash | 5.84 | 23.78 | +0.87/+0.32 | +0.79/+0.38 |
| person | 28.76 | 30.71 | +0.22/+0.01 | +0.22/+0.00 |
| plant | 31.82 | 10.1 | +0.81/+0.43 | +1.03/+0.30 |
| box | 28.95 | 40.05 | +0.79/+0.19 | +0.76/+0.17 |
| chair-2 | 42.94 | 5.59 | +0.17/+0.14 | +0.34/-0.02 |

