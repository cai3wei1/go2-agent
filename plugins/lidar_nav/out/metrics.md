# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-13 18:28:09
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench.py --dataset all`

## clean

- map points: 16588
- coverage: 1.00 (observed 10/10)
- detections: 11, one-to-one matched: 10
- missed: []
- false alarms: 1
- over-segmented truth: ['table', 'chair-2']
- under-segmented clusters: 2
- class accuracy: 0.8 (8/10)
- centre error (m): mean 0.213 / median 0.173 / p90 0.443 / max 0.545
- |L error| (m): mean 0.214 / median 0.137 / p90 0.584 / max 0.591
- |W error| (m): mean 0.202 / median 0.184 / p90 0.364 / max 0.399
- |H error| (m): mean 0.314 / median 0.186 / p90 0.841 / max 0.850
- |yaw error| reliable (deg): mean 2.775 / median 0.974 / p90 6.978 / max 9.150
- timing: 9.35 ms median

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
| person | person | other/plant | 125 | 0.004 | -1.91 | -0.24/-0.03/-0.44 |
| cabinet | cabinet | other/plant | 420 | 0.052 | -0.04 | -0.02/-0.07/-0.84 |
| trash | trash | other/trash | 145 | 0.117 | 43.35 | +0.07/-0.10/-0.06 |
| chair-2 | chair | chair/- | 143 | 0.154 | -0.06 | +0.25/+0.18/-0.20 |
| box | box | cube/- | 140 | 0.159 | 44.65 | +0.14/-0.13/-0.05 |
| plant | plant | chair/- | 102 | 0.188 | 43.12 | +0.14/-0.19/-0.30 |
| chair-1 | chair | chair/- | 25 | 0.22 | -6.3 | -0.00/-0.36/-0.17 |
| fridge | fridge | other/plant | 228 | 0.264 | -40.3 | +0.10/-0.28/-0.85 |
| sofa | sofa | other/sofa | 445 | 0.432 | -0.0 | +0.58/-0.40/-0.07 |
| table | table | chair/- | 47 | 0.545 | 9.15 | -0.59/-0.29/-0.15 |

ablation wall-removal off: clusters 15, matched 7, FA 2, over 3, centre median 0.195 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 15 | 10 | 7 | 0.173 | 4 | 3 | 3 |
| 0.08 | 5 | 14 | 9 | 6 | 0.159 | 5 | 3 | 3 |
| 0.08 | 10 | 14 | 9 | 5 | 0.176 | 5 | 2 | 4 |
| 0.1 | 3 | 15 | 10 | 8 | 0.173 | 2 | 2 | 3 |
| 0.1 | 5 | 15 | 10 | 8 | 0.175 | 3 | 2 | 4 |
| 0.1 | 10 | 14 | 9 | 6 | 0.159 | 5 | 2 | 4 |
| 0.12 | 3 | 14 | 10 | 7 | 0.173 | 0 | 1 | 1 |
| 0.12 | 5 | 14 | 10 | 8 | 0.173 | 1 | 2 | 2 |
| 0.12 | 10 | 11 | 9 | 7 | 0.159 | 2 | 2 | 3 |
| 0.15 | 3 | 16 | 10 | 7 | 0.173 | 1 | 2 | 1 |
| 0.15 | 5 | 16 | 10 | 7 | 0.173 | 1 | 2 | 1 |
| 0.15 | 10 | 14 | 10 | 8 | 0.173 | 1 | 2 | 2 |
| 0.2 | 3 | 16 | 10 | 8 | 0.189 | 1 | 2 | 1 |
| 0.2 | 5 | 16 | 10 | 8 | 0.189 | 1 | 2 | 1 |
| 0.2 | 10 | 16 | 10 | 7 | 0.148 | 1 | 2 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 7.72 / max 44.65 deg
- PCA |yaw err|: median 23.67 / max 43.48 deg
- minAreaRect |L err| median 0.137 m; PCA |L err| median 0.137 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| person | 1.91 | 23.12 | -0.24/-0.03 | -0.19/+0.02 |
| cabinet | 0.04 | 3.64 | -0.02/-0.07 | -0.00/-0.07 |
| trash | 43.35 | 41.89 | +0.07/-0.10 | +0.07/-0.09 |
| chair-2 | 0.06 | 24.21 | +0.25/+0.18 | +0.44/+0.12 |
| box | 44.65 | 38.92 | +0.14/-0.13 | +0.14/-0.12 |
| plant | 43.12 | 39.6 | +0.14/-0.19 | +0.14/-0.19 |
| chair-1 | 6.3 | 1.81 | -0.00/-0.36 | +0.00/-0.36 |
| fridge | 40.3 | 43.49 | +0.10/-0.28 | +0.10/-0.25 |
| sofa | 0.0 | 3.44 | +0.58/-0.40 | +0.58/-0.41 |
| table | 9.15 | 13.75 | -0.59/-0.29 | -0.64/-0.30 |

## drift

- map points: 17298
- coverage: 1.00 (observed 10/10)
- detections: 16, one-to-one matched: 10
- missed: []
- false alarms: 6
- over-segmented truth: ['sofa', 'table']
- under-segmented clusters: 1
- class accuracy: 0.7 (7/10)
- centre error (m): mean 0.250 / median 0.177 / p90 0.547 / max 0.584
- |L error| (m): mean 0.272 / median 0.157 / p90 0.575 / max 0.940
- |W error| (m): mean 0.279 / median 0.254 / p90 0.563 / max 0.656
- |H error| (m): mean 0.289 / median 0.121 / p90 0.842 / max 0.864
- |yaw error| reliable (deg): mean 16.719 / median 17.011 / p90 27.315 / max 30.148
- timing: 10.94 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 1 |
| chair | 0 | 1 | 1 | 0 |
| table | 0 | 0 | 0 | 1 |
| other | 0 | 0 | 0 | 6 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| person | person | other/plant | 129 | 0.073 | -30.15 | -0.14/-0.03/-0.55 |
| trash | trash | other/trash | 160 | 0.092 | -39.83 | +0.14/-0.06/-0.06 |
| chair-1 | chair | chair/- | 44 | 0.152 | 0.98 | +0.14/-0.36/-0.05 |
| cabinet | cabinet | other/plant | 440 | 0.154 | 13.32 | -0.00/-0.08/-0.84 |
| plant | plant | other/plant | 107 | 0.156 | -38.56 | +0.17/-0.20/-0.16 |
| box | box | other/trash | 159 | 0.198 | 43.69 | +0.20/-0.09/-0.05 |
| chair-2 | chair | table/- | 234 | 0.254 | 0.76 | +0.94/+0.66/-0.15 |
| fridge | fridge | other/plant | 265 | 0.292 | -39.02 | +0.07/-0.31/-0.86 |
| sofa | sofa | other/sofa | 397 | 0.543 | -2.71 | +0.53/-0.55/-0.07 |
| table | table | other/trash | 84 | 0.584 | -20.7 | -0.39/-0.46/-0.09 |

ablation wall-removal off: clusters 13, matched 7, FA 3, over 2, centre median 0.254 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 14 | 10 | 6 | 0.189 | 0 | 1 | 1 |
| 0.08 | 5 | 18 | 10 | 6 | 0.177 | 4 | 2 | 3 |
| 0.08 | 10 | 17 | 10 | 6 | 0.193 | 4 | 2 | 3 |
| 0.1 | 3 | 13 | 10 | 6 | 0.186 | 2 | 1 | 1 |
| 0.1 | 5 | 12 | 10 | 6 | 0.186 | 1 | 1 | 1 |
| 0.1 | 10 | 18 | 10 | 6 | 0.176 | 5 | 2 | 3 |
| 0.12 | 3 | 16 | 10 | 7 | 0.181 | 6 | 2 | 1 |
| 0.12 | 5 | 16 | 10 | 7 | 0.177 | 6 | 2 | 1 |
| 0.12 | 10 | 15 | 10 | 7 | 0.171 | 4 | 3 | 1 |
| 0.15 | 3 | 16 | 10 | 7 | 0.181 | 5 | 2 | 1 |
| 0.15 | 5 | 16 | 10 | 7 | 0.179 | 5 | 2 | 1 |
| 0.15 | 10 | 14 | 10 | 7 | 0.179 | 4 | 2 | 1 |
| 0.2 | 3 | 19 | 10 | 8 | 0.181 | 8 | 3 | 1 |
| 0.2 | 5 | 19 | 10 | 7 | 0.181 | 8 | 3 | 1 |
| 0.2 | 10 | 17 | 10 | 7 | 0.181 | 7 | 2 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 25.43 / max 43.69 deg
- PCA |yaw err|: median 22.57 / max 41.14 deg
- minAreaRect |L err| median 0.157 m; PCA |L err| median 0.158 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| person | 30.15 | 34.6 | -0.14/-0.03 | -0.14/-0.04 |
| trash | 39.83 | 29.63 | +0.14/-0.06 | +0.12/-0.06 |
| chair-1 | 0.98 | 1.21 | +0.14/-0.36 | +0.14/-0.36 |
| cabinet | 13.32 | 1.17 | -0.00/-0.08 | +0.03/-0.11 |
| plant | 38.56 | 41.14 | +0.17/-0.20 | +0.18/-0.22 |
| box | 43.69 | 39.04 | +0.20/-0.09 | +0.20/-0.08 |
| chair-2 | 0.76 | 15.52 | +0.94/+0.66 | +1.10/+0.57 |
| fridge | 39.02 | 39.87 | +0.07/-0.31 | +0.07/-0.30 |
| sofa | 2.71 | 0.53 | +0.53/-0.55 | +0.55/-0.60 |
| table | 20.7 | 2.26 | -0.39/-0.46 | -0.35/-0.57 |

