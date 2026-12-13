# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-13 17:16:04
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
- timing: 9.45 ms median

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

- map points: 17734
- coverage: 1.00 (observed 10/10)
- detections: 22, one-to-one matched: 8
- missed: ['cabinet', 'fridge']
- false alarms: 14
- over-segmented truth: ['table', 'person']
- under-segmented clusters: 1
- class accuracy: 0.5 (4/8)
- centre error (m): mean 0.255 / median 0.198 / p90 0.481 / max 0.549
- |L error| (m): mean 0.270 / median 0.184 / p90 0.570 / max 1.055
- |W error| (m): mean 0.304 / median 0.234 / p90 0.687 / max 0.721
- |H error| (m): mean 0.160 / median 0.122 / p90 0.293 / max 0.506
- |yaw error| reliable (deg): mean 5.307 / median 2.281 / p90 10.757 / max 12.875
- timing: 17.66 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 1 |
| chair | 0 | 1 | 1 | 0 |
| table | 0 | 0 | 1 | 0 |
| other | 0 | 1 | 1 | 2 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| person | person | other/plant | 110 | 0.116 | -12.88 | -0.04/-0.01/-0.51 |
| trash | trash | other/trash | 179 | 0.141 | -13.45 | +0.36/+0.06/-0.06 |
| chair-1 | chair | chair/- | 36 | 0.15 | 0.52 | +0.10/-0.30/-0.10 |
| plant | plant | chair/- | 85 | 0.18 | -38.37 | -0.01/-0.17/-0.20 |
| chair-2 | chair | table/- | 230 | 0.215 | 4.81 | +1.05/+0.43/-0.15 |
| box | box | other/trash | 203 | 0.238 | -39.98 | +0.27/-0.07/-0.05 |
| sofa | sofa | table/- | 406 | 0.452 | -0.76 | -0.00/-0.72/-0.07 |
| table | table | table/- | 86 | 0.549 | -2.28 | -0.31/-0.67/-0.14 |

ablation wall-removal off: clusters 17, matched 6, FA 7, over 2, centre median 0.183 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 21 | 8 | 4 | 0.169 | 13 | 2 | 3 |
| 0.08 | 5 | 20 | 8 | 4 | 0.205 | 12 | 2 | 3 |
| 0.08 | 10 | 25 | 9 | 5 | 0.249 | 15 | 4 | 3 |
| 0.1 | 3 | 22 | 8 | 4 | 0.151 | 14 | 4 | 2 |
| 0.1 | 5 | 20 | 8 | 4 | 0.156 | 12 | 3 | 2 |
| 0.1 | 10 | 22 | 9 | 5 | 0.231 | 12 | 2 | 3 |
| 0.12 | 3 | 24 | 8 | 4 | 0.187 | 14 | 3 | 1 |
| 0.12 | 5 | 24 | 8 | 4 | 0.198 | 14 | 2 | 1 |
| 0.12 | 10 | 22 | 8 | 5 | 0.159 | 14 | 4 | 3 |
| 0.15 | 3 | 24 | 8 | 4 | 0.226 | 14 | 3 | 1 |
| 0.15 | 5 | 24 | 8 | 4 | 0.226 | 14 | 3 | 1 |
| 0.15 | 10 | 21 | 8 | 4 | 0.194 | 12 | 1 | 1 |
| 0.2 | 3 | 20 | 7 | 3 | 0.238 | 9 | 2 | 2 |
| 0.2 | 5 | 21 | 7 | 3 | 0.238 | 10 | 2 | 1 |
| 0.2 | 10 | 23 | 8 | 3 | 0.275 | 14 | 3 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 8.84 / max 39.98 deg
- PCA |yaw err|: median 19.70 / max 41.67 deg
- minAreaRect |L err| median 0.184 m; PCA |L err| median 0.192 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| person | 12.88 | 19.51 | -0.04/-0.01 | -0.05/-0.01 |
| trash | 13.45 | 22.67 | +0.36/+0.06 | +0.40/+0.03 |
| chair-1 | 0.52 | 0.91 | +0.10/-0.30 | +0.10/-0.30 |
| plant | 38.37 | 41.67 | -0.01/-0.17 | -0.01/-0.18 |
| chair-2 | 4.81 | 19.88 | +1.05/+0.43 | +1.21/+0.30 |
| box | 39.98 | 41.45 | +0.27/-0.07 | +0.28/-0.08 |
| sofa | 0.76 | 2.15 | -0.00/-0.72 | -0.00/-0.73 |
| table | 2.28 | 0.83 | -0.31/-0.67 | -0.31/-0.67 |

