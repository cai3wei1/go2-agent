# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-13 16:57:38
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench.py --dataset all`

## clean

- map points: 16560
- coverage: 1.00 (observed 10/10)
- detections: 9, one-to-one matched: 8
- missed: ['cabinet', 'fridge']
- false alarms: 1
- over-segmented truth: ['table', 'chair-2']
- under-segmented clusters: 2
- class accuracy: 0.875 (7/8)
- centre error (m): mean 0.280 / median 0.179 / p90 0.590 / max 0.654
- |L error| (m): mean 0.331 / median 0.175 / p90 0.712 / max 1.453
- |W error| (m): mean 0.217 / median 0.121 / p90 0.449 / max 0.650
- |H error| (m): mean 0.188 / median 0.146 / p90 0.413 / max 0.444
- |yaw error| reliable (deg): mean 5.941 / median 0.962 / p90 13.321 / max 16.411
- timing: 9.96 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 1 | 0 | 0 | 0 |
| chair | 0 | 1 | 0 | 1 |
| table | 0 | 0 | 1 | 0 |
| other | 0 | 0 | 0 | 4 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| person | person | other/plant | 125 | 0.006 | -0.96 | -0.24/-0.04/-0.44 |
| trash | trash | other/trash | 112 | 0.117 | -44.19 | +0.07/-0.10/-0.06 |
| chair-2 | chair | other/trash | 128 | 0.137 | -14.24 | +0.36/+0.02/-0.20 |
| box | box | cube/- | 102 | 0.161 | 44.69 | +0.11/-0.14/-0.05 |
| chair-1 | chair | chair/- | 25 | 0.197 | -0.07 | -0.01/-0.36/-0.17 |
| sofa | sofa | other/sofa | 381 | 0.404 | 16.41 | +0.01/-0.33/-0.12 |
| table | table | table/- | 85 | 0.562 | 0.45 | -0.39/-0.65/-0.06 |
| plant | plant | other/sofa | 597 | 0.654 | 1.11 | +1.45/+0.10/+0.40 |

ablation wall-removal off: clusters 15, matched 7, FA 1, over 2, centre median 0.161 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 13 | 9 | 7 | 0.161 | 3 | 2 | 4 |
| 0.08 | 5 | 14 | 9 | 7 | 0.161 | 4 | 2 | 4 |
| 0.08 | 10 | 17 | 9 | 5 | 0.161 | 7 | 2 | 4 |
| 0.1 | 3 | 15 | 10 | 9 | 0.179 | 2 | 2 | 3 |
| 0.1 | 5 | 15 | 10 | 10 | 0.179 | 2 | 2 | 3 |
| 0.1 | 10 | 17 | 9 | 6 | 0.203 | 6 | 3 | 4 |
| 0.12 | 3 | 12 | 8 | 7 | 0.179 | 0 | 1 | 1 |
| 0.12 | 5 | 13 | 8 | 7 | 0.179 | 1 | 2 | 2 |
| 0.12 | 10 | 11 | 7 | 7 | 0.161 | 2 | 2 | 2 |
| 0.15 | 3 | 14 | 8 | 7 | 0.179 | 1 | 2 | 1 |
| 0.15 | 5 | 14 | 8 | 7 | 0.179 | 1 | 2 | 1 |
| 0.15 | 10 | 14 | 8 | 8 | 0.186 | 2 | 2 | 2 |
| 0.2 | 3 | 14 | 8 | 6 | 0.179 | 1 | 2 | 1 |
| 0.2 | 5 | 14 | 8 | 6 | 0.179 | 1 | 2 | 1 |
| 0.2 | 10 | 13 | 8 | 6 | 0.179 | 0 | 1 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 7.68 / max 44.69 deg
- PCA |yaw err|: median 15.40 / max 44.53 deg
- minAreaRect |L err| median 0.175 m; PCA |L err| median 0.153 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| person | 0.96 | 23.84 | -0.24/-0.04 | -0.20/+0.01 |
| trash | 44.19 | 44.53 | +0.07/-0.10 | +0.07/-0.10 |
| chair-2 | 14.24 | 25.41 | +0.36/+0.02 | +0.42/+0.03 |
| box | 44.69 | 39.68 | +0.11/-0.14 | +0.11/-0.12 |
| chair-1 | 0.07 | 2.29 | -0.01/-0.36 | -0.01/-0.36 |
| sofa | 16.41 | 3.94 | +0.01/-0.33 | -0.02/-0.35 |
| table | 0.45 | 0.85 | -0.39/-0.65 | -0.39/-0.65 |
| plant | 1.11 | 6.96 | +1.45/+0.10 | +1.44/+0.12 |

## drift

- map points: 17937
- coverage: 1.00 (observed 10/10)
- detections: 22, one-to-one matched: 6
- missed: ['chair-1', 'chair-2', 'plant']
- false alarms: 16
- over-segmented truth: ['table', 'person']
- under-segmented clusters: 0
- class accuracy: 0.833 (5/6)
- centre error (m): mean 0.411 / median 0.452 / p90 0.602 / max 0.611
- |L error| (m): mean 0.728 / median 0.378 / p90 1.642 / max 2.003
- |W error| (m): mean 0.260 / median 0.154 / p90 0.614 / max 0.650
- |H error| (m): mean 0.598 / median 0.610 / p90 1.095 / max 1.250
- |yaw error| reliable (deg): mean 20.351 / median 25.513 / p90 28.108 / max 28.757
- timing: 18.58 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 1 |
| chair | 0 | 0 | 0 | 0 |
| table | 0 | 0 | 1 | 0 |
| other | 0 | 0 | 0 | 4 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| trash | trash | other/trash | 154 | 0.137 | 26.52 | +0.35/+0.28/-0.06 |
| person | person | other/plant | 137 | 0.218 | -28.76 | +0.22/+0.01/-0.47 |
| cabinet | cabinet | other/sofa | 529 | 0.352 | -25.51 | +0.41/+0.01/-0.94 |
| fridge | fridge | other/sofa | 712 | 0.553 | -34.81 | +1.28/-0.02/-0.75 |
| box | box | other/sofa | 486 | 0.593 | 42.0 | +2.00/+0.58/+1.25 |
| table | table | table/- | 60 | 0.611 | -6.78 | -0.11/-0.65/-0.12 |

ablation wall-removal off: clusters 19, matched 3, FA 9, over 2, centre median 0.218 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 31 | 8 | 5 | 0.444 | 19 | 3 | 2 |
| 0.08 | 5 | 34 | 9 | 7 | 0.413 | 21 | 4 | 3 |
| 0.08 | 10 | 28 | 9 | 6 | 0.417 | 16 | 6 | 4 |
| 0.1 | 3 | 37 | 8 | 4 | 0.272 | 22 | 4 | 3 |
| 0.1 | 5 | 36 | 8 | 5 | 0.380 | 22 | 4 | 4 |
| 0.1 | 10 | 34 | 10 | 8 | 0.433 | 17 | 6 | 2 |
| 0.12 | 3 | 24 | 7 | 5 | 0.508 | 10 | 2 | 0 |
| 0.12 | 5 | 28 | 6 | 5 | 0.452 | 16 | 2 | 0 |
| 0.12 | 10 | 26 | 8 | 5 | 0.450 | 16 | 2 | 1 |
| 0.15 | 3 | 20 | 6 | 4 | 0.453 | 8 | 0 | 0 |
| 0.15 | 5 | 23 | 7 | 5 | 0.553 | 11 | 0 | 0 |
| 0.15 | 10 | 27 | 7 | 5 | 0.552 | 17 | 1 | 0 |
| 0.2 | 3 | 17 | 6 | 4 | 0.360 | 7 | 0 | 0 |
| 0.2 | 5 | 17 | 6 | 4 | 0.447 | 7 | 0 | 0 |
| 0.2 | 10 | 23 | 7 | 4 | 0.553 | 11 | 0 | 0 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 27.64 / max 42.00 deg
- PCA |yaw err|: median 25.05 / max 44.47 deg
- minAreaRect |L err| median 0.378 m; PCA |L err| median 0.399 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| trash | 26.52 | 19.39 | +0.35/+0.28 | +0.37/+0.33 |
| person | 28.76 | 30.71 | +0.22/+0.01 | +0.22/+0.00 |
| cabinet | 25.51 | 14.44 | +0.41/+0.01 | +0.43/-0.00 |
| fridge | 34.81 | 36.21 | +1.28/-0.02 | +1.27/-0.03 |
| box | 42.0 | 44.47 | +2.00/+0.58 | +2.02/+0.55 |
| table | 6.78 | 6.43 | -0.11/-0.65 | -0.11/-0.65 |

