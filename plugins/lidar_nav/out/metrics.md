# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-13 22:48:26
- command: `/home/student/go2-agent/myenv/bin/python bench.py --dataset all --max-poses 10`

## clean

- map points: 16178
- coverage: 0.46 (observed 52/10)
- detections: 12, one-to-one matched: 11
- missed: ['frl_apartment_basket-000', 'frl_apartment_bin_03-004', 'frl_apartment_chair_05-008', 'frl_apartment_chair_05-009', 'frl_apartment_cushion_03-012', 'frl_apartment_cushion_03-013', 'frl_apartment_table_04-014', 'frl_apartment_indoor_plant_02-015', 'frl_apartment_table_03-019', 'frl_apartment_cushion_01-020', 'frl_apartment_chair_01-021', 'frl_apartment_chair_01-022', 'frl_apartment_towel-023', 'frl_apartment_lamp_01-024', 'frl_apartment_stool_02-025', 'frl_apartment_remote-control_01-026', 'frl_apartment_remote-control_01-027', 'frl_apartment_tv_object-028', 'frl_apartment_tv_screen-029', 'frl_apartment_wall_cabinet_02-030', 'frl_apartment_picture_04-031', 'frl_apartment_book_02-032', 'frl_apartment_book_03-033', 'frl_apartment_book_04-034', 'frl_apartment_book_06-035', 'frl_apartment_book_05-036', 'frl_apartment_book_01-037', 'frl_apartment_book_05-038', 'frl_apartment_book_01-039', 'frl_apartment_book_01-040', 'frl_apartment_book_01-041', 'frl_apartment_book_05-042', 'frl_apartment_book_02-043', 'frl_apartment_book_06-044', 'frl_apartment_book_04-045', 'frl_apartment_book_04-046', 'frl_apartment_book_03-047', 'frl_apartment_book_03-048', 'frl_apartment_mat-057', 'frl_apartment_table_01-059', 'frl_apartment_monitor-060', 'frl_apartment_camera_02-061', 'frl_apartment_plate_01-062', 'frl_apartment_cup_03-063', 'frl_apartment_cup_01-064', 'frl_apartment_plate_02-065', 'frl_apartment_bowl_06-066', 'frl_apartment_cup_02-067', 'frl_apartment_sponge_dish-068', 'frl_apartment_kitchen_utensil_02-069', 'frl_apartment_small_appliance_01-070', 'frl_apartment_kitchen_utensil_04-071', 'frl_apartment_kitchen_utensil_03-072', 'frl_apartment_kitchen_utensil_03-073', 'frl_apartment_kitchen_utensil_03-074', 'frl_apartment_kitchen_utensil_03-075', 'frl_apartment_kitchen_utensil_03-076', 'frl_apartment_kitchen_utensil_03-077', 'frl_apartment_kitchen_utensil_03-078', 'frl_apartment_kitchen_utensil_03-079', 'frl_apartment_kitchen_utensil_06-080', 'frl_apartment_choppingboard_02-081', 'frl_apartment_picture_03-082', 'frl_apartment_knifeblock-083', 'frl_apartment_kitchen_utensil_08-084', 'frl_apartment_kitchen_utensil_09-085', 'frl_apartment_small_appliance_02-086', 'frl_apartment_setupbox-087', 'frl_apartment_picture_02-088', 'frl_apartment_umbrella-091', 'frl_apartment_picture_01-097', 'frl_apartment_bike_02-100', 'frl_apartment_monitor_stand-106', 'frl_apartment_box-108', 'frl_apartment_tvstand-112']
- false alarms: 1
- over-segmented truth: ['frl_apartment_sofa-011', 'frl_apartment_rug_02-018', 'frl_apartment_beanbag-099']
- under-segmented clusters: 7
- class accuracy: 0.818 (9/11)
- centre error (m): mean 0.330 / median 0.329 / p90 0.583 / max 0.592
- |L error| (m): mean 0.588 / median 0.403 / p90 1.204 / max 1.547
- |W error| (m): mean 0.320 / median 0.219 / p90 0.828 / max 0.852
- |H error| (m): mean 0.474 / median 0.340 / p90 1.242 / max 1.672
- |yaw error| reliable (deg): mean 10.268 / median 8.691 / p90 19.389 / max 22.981
- timing: 15.74 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 0 |
| chair | 0 | 0 | 0 | 0 |
| table | 0 | 0 | 0 | 0 |
| other | 0 | 1 | 1 | 9 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| frl_apartment_table_02-049 | frl_apartment_table_02 | table/- | 505 | 0.034 | 0.71 | +0.01/+0.06/-0.07 |
| frl_apartment_bin_01-002 | frl_apartment_bin_01 | other/sofa | 193 | 0.082 | 6.37 | +1.55/+0.32/+0.48 |
| frl_apartment_book_01-109 | frl_apartment_book_01 | other/cabinet | 39 | 0.151 | -37.88 | +0.40/+0.15/+1.67 |
| frl_apartment_indoor_plant_02-016 | frl_apartment_indoor_plant_02 | other/plant | 207 | 0.152 | 0.77 | +0.08/-0.22/-0.49 |
| frl_apartment_cloth_03-104 | frl_apartment_cloth_03 | other/sofa | 395 | 0.176 | 11.01 | +0.95/+0.85/+0.57 |
| frl_apartment_bike_01-001 | frl_apartment_bike_01 | other/sofa | 306 | 0.329 | 22.98 | +0.38/+0.11/-0.17 |
| frl_apartment_beanbag-098 | frl_apartment_beanbag | other/sofa | 370 | 0.462 | 43.49 | +0.51/-0.40/-0.09 |
| frl_apartment_cushion_03-010 | frl_apartment_cushion_03 | chair/- | 21 | 0.513 | 6.55 | +0.12/-0.33/+0.34 |
| frl_apartment_chair_04-055 | frl_apartment_chair_04 | other/cabinet | 460 | 0.551 | 0.0 | +1.20/+0.21/+1.24 |
| frl_apartment_beanbag-099 | frl_apartment_beanbag | other/sofa | 106 | 0.583 | 8.43 | +0.19/-0.83/-0.05 |
| frl_apartment_indoor_plant_01-058 | frl_apartment_indoor_plant_01 | other/sofa | 100 | 0.592 | -23.95 | +1.08/+0.05/-0.04 |

ablation wall-removal off: clusters 14, matched 8, FA 1, over 2, centre median 0.396 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 22 | 10 | 5 | 0.309 | 4 | 3 | 8 |
| 0.08 | 5 | 22 | 11 | 5 | 0.299 | 4 | 5 | 9 |
| 0.08 | 10 | 25 | 13 | 6 | 0.314 | 8 | 6 | 7 |
| 0.1 | 3 | 17 | 12 | 8 | 0.322 | 2 | 6 | 9 |
| 0.1 | 5 | 16 | 11 | 8 | 0.314 | 2 | 4 | 8 |
| 0.1 | 10 | 23 | 11 | 5 | 0.314 | 6 | 4 | 8 |
| 0.12 | 3 | 16 | 11 | 9 | 0.329 | 1 | 3 | 8 |
| 0.12 | 5 | 15 | 11 | 9 | 0.329 | 1 | 3 | 7 |
| 0.12 | 10 | 13 | 10 | 9 | 0.254 | 1 | 1 | 7 |
| 0.15 | 3 | 15 | 7 | 5 | 0.329 | 3 | 3 | 4 |
| 0.15 | 5 | 14 | 7 | 5 | 0.329 | 3 | 3 | 4 |
| 0.15 | 10 | 14 | 10 | 9 | 0.253 | 2 | 1 | 6 |
| 0.2 | 3 | 14 | 8 | 6 | 0.345 | 2 | 3 | 6 |
| 0.2 | 5 | 14 | 7 | 5 | 0.471 | 3 | 3 | 5 |
| 0.2 | 10 | 12 | 6 | 5 | 0.237 | 2 | 0 | 4 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 8.43 / max 43.49 deg
- PCA |yaw err|: median 10.15 / max 28.66 deg
- minAreaRect |L err| median 0.403 m; PCA |L err| median 0.394 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| frl_apartment_table_02-049 | 0.71 | 5.72 | +0.01/+0.06 | +0.00/+0.13 |
| frl_apartment_bin_01-002 | 6.37 | 15.08 | +1.55/+0.32 | +1.53/+0.33 |
| frl_apartment_book_01-109 | 37.88 | 28.66 | +0.40/+0.15 | +0.41/+0.15 |
| frl_apartment_indoor_plant_02-016 | 0.77 | 15.14 | +0.08/-0.22 | +0.10/-0.21 |
| frl_apartment_cloth_03-104 | 11.01 | 9.12 | +0.95/+0.85 | +0.92/+0.94 |
| frl_apartment_bike_01-001 | 22.98 | 14.86 | +0.38/+0.11 | +0.39/+0.10 |
| frl_apartment_beanbag-098 | 43.49 | 22.13 | +0.51/-0.40 | +0.39/-0.26 |
| frl_apartment_cushion_03-010 | 6.55 | 8.48 | +0.12/-0.33 | +0.12/-0.33 |
| frl_apartment_chair_04-055 | 0.0 | 10.04 | +1.20/+0.21 | +1.19/+0.27 |
| frl_apartment_beanbag-099 | 8.43 | 3.7 | +0.19/-0.83 | +0.19/-0.86 |
| frl_apartment_indoor_plant_01-058 | 23.95 | 10.15 | +1.08/+0.05 | +1.09/-0.19 |

## drift

- map points: 16501
- coverage: 0.18 (observed 20/10)
- detections: 13, one-to-one matched: 4
- missed: ['frl_apartment_basket-000', 'frl_apartment_bike_01-001', 'frl_apartment_bin_01-002', 'frl_apartment_bin_02-003', 'frl_apartment_bin_03-004', 'frl_apartment_wall_cabinet_01-005', 'frl_apartment_clock-006', 'frl_apartment_stool_02-007', 'frl_apartment_chair_05-008', 'frl_apartment_chair_05-009', 'frl_apartment_cushion_03-010', 'frl_apartment_sofa-011', 'frl_apartment_cushion_03-012', 'frl_apartment_cushion_03-013', 'frl_apartment_table_04-014', 'frl_apartment_indoor_plant_02-015', 'frl_apartment_table_03-019', 'frl_apartment_cushion_01-020', 'frl_apartment_chair_01-021', 'frl_apartment_chair_01-022', 'frl_apartment_towel-023', 'frl_apartment_lamp_01-024', 'frl_apartment_stool_02-025', 'frl_apartment_remote-control_01-026', 'frl_apartment_remote-control_01-027', 'frl_apartment_tv_object-028', 'frl_apartment_tv_screen-029', 'frl_apartment_wall_cabinet_02-030', 'frl_apartment_picture_04-031', 'frl_apartment_book_02-032', 'frl_apartment_book_03-033', 'frl_apartment_book_04-034', 'frl_apartment_book_06-035', 'frl_apartment_book_05-036', 'frl_apartment_book_01-037', 'frl_apartment_book_05-038', 'frl_apartment_book_01-039', 'frl_apartment_book_01-040', 'frl_apartment_book_01-041', 'frl_apartment_book_05-042', 'frl_apartment_book_02-043', 'frl_apartment_book_06-044', 'frl_apartment_book_04-045', 'frl_apartment_book_04-046', 'frl_apartment_book_03-047', 'frl_apartment_book_03-048', 'frl_apartment_bowl_07-050', 'frl_apartment_pan_01-052', 'frl_apartment_chair_04-055', 'frl_apartment_chair_04-056', 'frl_apartment_indoor_plant_01-058', 'frl_apartment_table_01-059', 'frl_apartment_monitor-060', 'frl_apartment_camera_02-061', 'frl_apartment_plate_01-062', 'frl_apartment_cup_03-063', 'frl_apartment_cup_01-064', 'frl_apartment_plate_02-065', 'frl_apartment_bowl_06-066', 'frl_apartment_cup_02-067', 'frl_apartment_sponge_dish-068', 'frl_apartment_kitchen_utensil_02-069', 'frl_apartment_small_appliance_01-070', 'frl_apartment_kitchen_utensil_04-071', 'frl_apartment_kitchen_utensil_03-072', 'frl_apartment_kitchen_utensil_03-073', 'frl_apartment_kitchen_utensil_03-074', 'frl_apartment_kitchen_utensil_03-075', 'frl_apartment_kitchen_utensil_03-076', 'frl_apartment_kitchen_utensil_03-077', 'frl_apartment_kitchen_utensil_03-078', 'frl_apartment_kitchen_utensil_03-079', 'frl_apartment_kitchen_utensil_06-080', 'frl_apartment_choppingboard_02-081', 'frl_apartment_picture_03-082', 'frl_apartment_knifeblock-083', 'frl_apartment_kitchen_utensil_08-084', 'frl_apartment_kitchen_utensil_09-085', 'frl_apartment_small_appliance_02-086', 'frl_apartment_setupbox-087', 'frl_apartment_picture_02-088', 'frl_apartment_handbag-089', 'frl_apartment_rack_01-090', 'frl_apartment_umbrella-091', 'frl_apartment_shoe_01-092', 'frl_apartment_shoe_02-093', 'frl_apartment_shoe_03-094', 'frl_apartment_shoe_04-095', 'frl_apartment_cloth_02-096', 'frl_apartment_picture_01-097', 'frl_apartment_beanbag-098', 'frl_apartment_beanbag-099', 'frl_apartment_lamp_02-101', 'frl_apartment_cloth_01-103', 'frl_apartment_cloth_03-104', 'frl_apartment_shoebox_01-105', 'frl_apartment_monitor_stand-106', 'frl_apartment_box-107', 'frl_apartment_box-108', 'frl_apartment_book_01-109', 'frl_apartment_book_01-110', 'frl_apartment_book_01-111', 'frl_apartment_tvstand-112']
- false alarms: 9
- over-segmented truth: ['frl_apartment_rug_01-017']
- under-segmented clusters: 2
- class accuracy: 0.25 (1/4)
- centre error (m): mean 0.377 / median 0.343 / p90 0.593 / max 0.676
- |L error| (m): mean 0.445 / median 0.283 / p90 0.868 / max 1.106
- |W error| (m): mean 0.264 / median 0.225 / p90 0.458 / max 0.520
- |H error| (m): mean 0.693 / median 0.642 / p90 1.011 / max 1.085
- |yaw error| reliable (deg): mean 40.964 / median 40.964 / p90 43.930 / max 44.672
- timing: 19.44 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 0 |
| chair | 0 | 0 | 0 | 0 |
| table | 0 | 0 | 0 | 0 |
| other | 1 | 1 | 1 | 1 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| frl_apartment_lamp_02-102 | frl_apartment_lamp_02 | other/sofa | 111 | 0.145 | -22.17 | +1.11/+0.09/+0.40 |
| frl_apartment_indoor_plant_02-016 | frl_apartment_indoor_plant_02 | chair/- | 23 | 0.285 | -8.52 | -0.11/-0.52/-1.08 |
| frl_apartment_mat-057 | frl_apartment_mat | table/- | 560 | 0.4 | -44.67 | +0.31/+0.31/+0.84 |
| frl_apartment_picture_01-097 | frl_apartment_picture_01 | cube/- | 30 | 0.676 | 37.26 | -0.25/+0.14/-0.45 |

ablation wall-removal off: clusters 14, matched 4, FA 5, over 1, centre median 0.343 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 24 | 4 | 2 | 0.379 | 13 | 0 | 1 |
| 0.08 | 5 | 26 | 4 | 3 | 0.358 | 16 | 0 | 1 |
| 0.08 | 10 | 26 | 6 | 4 | 0.333 | 17 | 5 | 3 |
| 0.1 | 3 | 18 | 3 | 1 | 0.400 | 10 | 0 | 1 |
| 0.1 | 5 | 20 | 4 | 2 | 0.454 | 12 | 0 | 1 |
| 0.1 | 10 | 23 | 4 | 3 | 0.420 | 17 | 2 | 1 |
| 0.12 | 3 | 18 | 4 | 1 | 0.343 | 10 | 1 | 2 |
| 0.12 | 5 | 17 | 4 | 1 | 0.343 | 9 | 1 | 2 |
| 0.12 | 10 | 21 | 4 | 3 | 0.302 | 14 | 0 | 1 |
| 0.15 | 3 | 18 | 3 | 0 | 0.400 | 10 | 0 | 1 |
| 0.15 | 5 | 17 | 4 | 1 | 0.523 | 9 | 0 | 1 |
| 0.15 | 10 | 21 | 6 | 4 | 0.300 | 11 | 1 | 2 |
| 0.2 | 3 | 16 | 3 | 0 | 0.400 | 7 | 0 | 1 |
| 0.2 | 5 | 15 | 3 | 0 | 0.400 | 7 | 0 | 1 |
| 0.2 | 10 | 18 | 4 | 1 | 0.511 | 10 | 0 | 1 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 29.71 / max 44.67 deg
- PCA |yaw err|: median 27.46 / max 29.24 deg
- minAreaRect |L err| median 0.283 m; PCA |L err| median 0.321 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| frl_apartment_lamp_02-102 | 22.17 | 29.24 | +1.11/+0.09 | +1.10/-0.01 |
| frl_apartment_indoor_plant_02-016 | 8.52 | 10.79 | -0.11/-0.52 | -0.10/-0.51 |
| frl_apartment_mat-057 | 44.67 | 27.16 | +0.31/+0.31 | +0.42/+0.56 |
| frl_apartment_picture_01-097 | 37.26 | 27.77 | -0.25/+0.14 | -0.23/+0.15 |

