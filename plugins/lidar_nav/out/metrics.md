# bench.py 输出（自动生成，数字与 out/metrics.json 一致）

- generated_at: 2026-12-14 04:49:03
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench.py --dataset clean --recapture --settle 10 --max-poses 10`

## clean

- map points: 16570
- coverage: 0.42 (observed 48/10)
- detections: 11, one-to-one matched: 10
- missed: ['frl_apartment_basket-000', 'frl_apartment_bin_03-004', 'frl_apartment_wall_cabinet_01-005', 'frl_apartment_clock-006', 'frl_apartment_chair_05-008', 'frl_apartment_chair_05-009', 'frl_apartment_cushion_03-012', 'frl_apartment_cushion_03-013', 'frl_apartment_table_04-014', 'frl_apartment_indoor_plant_02-015', 'frl_apartment_table_03-019', 'frl_apartment_cushion_01-020', 'frl_apartment_chair_01-021', 'frl_apartment_chair_01-022', 'frl_apartment_towel-023', 'frl_apartment_lamp_01-024', 'frl_apartment_stool_02-025', 'frl_apartment_remote-control_01-026', 'frl_apartment_remote-control_01-027', 'frl_apartment_tv_object-028', 'frl_apartment_tv_screen-029', 'frl_apartment_wall_cabinet_02-030', 'frl_apartment_picture_04-031', 'frl_apartment_book_02-032', 'frl_apartment_book_03-033', 'frl_apartment_book_04-034', 'frl_apartment_book_06-035', 'frl_apartment_book_05-036', 'frl_apartment_book_01-037', 'frl_apartment_book_05-038', 'frl_apartment_book_01-039', 'frl_apartment_book_01-040', 'frl_apartment_book_01-041', 'frl_apartment_book_05-042', 'frl_apartment_book_02-043', 'frl_apartment_book_06-044', 'frl_apartment_book_04-045', 'frl_apartment_book_04-046', 'frl_apartment_book_03-047', 'frl_apartment_book_03-048', 'frl_apartment_mat-057', 'frl_apartment_table_01-059', 'frl_apartment_monitor-060', 'frl_apartment_camera_02-061', 'frl_apartment_plate_01-062', 'frl_apartment_cup_03-063', 'frl_apartment_cup_01-064', 'frl_apartment_plate_02-065', 'frl_apartment_bowl_06-066', 'frl_apartment_cup_02-067', 'frl_apartment_sponge_dish-068', 'frl_apartment_kitchen_utensil_02-069', 'frl_apartment_small_appliance_01-070', 'frl_apartment_kitchen_utensil_04-071', 'frl_apartment_kitchen_utensil_03-072', 'frl_apartment_kitchen_utensil_03-073', 'frl_apartment_kitchen_utensil_03-074', 'frl_apartment_kitchen_utensil_03-075', 'frl_apartment_kitchen_utensil_03-076', 'frl_apartment_kitchen_utensil_03-077', 'frl_apartment_kitchen_utensil_03-078', 'frl_apartment_kitchen_utensil_03-079', 'frl_apartment_kitchen_utensil_06-080', 'frl_apartment_choppingboard_02-081', 'frl_apartment_picture_03-082', 'frl_apartment_knifeblock-083', 'frl_apartment_kitchen_utensil_08-084', 'frl_apartment_kitchen_utensil_09-085', 'frl_apartment_setupbox-087', 'frl_apartment_picture_02-088', 'frl_apartment_umbrella-091', 'frl_apartment_picture_01-097', 'frl_apartment_bike_02-100', 'frl_apartment_shoebox_01-105', 'frl_apartment_monitor_stand-106', 'frl_apartment_box-107', 'frl_apartment_box-108', 'frl_apartment_book_01-109', 'frl_apartment_book_01-110', 'frl_apartment_book_01-111', 'frl_apartment_tvstand-112']
- false alarms: 1
- over-segmented truth: ['frl_apartment_rug_02-018']
- under-segmented clusters: 6
- class accuracy: 0.6 (6/10)
- centre error (m): mean 0.361 / median 0.401 / p90 0.557 / max 0.588
- |L error| (m): mean 0.469 / median 0.243 / p90 1.060 / max 1.195
- |W error| (m): mean 0.394 / median 0.350 / p90 0.802 / max 0.855
- |H error| (m): mean 0.324 / median 0.349 / p90 0.567 / max 0.792
- |yaw error| reliable (deg): mean 11.367 / median 10.317 / p90 20.660 / max 23.245
- timing: 19.42 ms median

confusion matrix (rows truth, cols pred):

| truth\pred | cube | chair | table | other |
|---|---|---|---|---|
| cube | 0 | 0 | 0 | 0 |
| chair | 0 | 0 | 0 | 0 |
| table | 0 | 0 | 0 | 0 |
| other | 0 | 3 | 1 | 6 |

per-object:

| id | kind | pred | pts | c_err(m) | yaw_err(deg) | size_err L/W/H (m) |
|---|---|---|---|---|---|---|
| frl_apartment_bin_02-003 | frl_apartment_bin_02 | chair/- | 128 | 0.068 | -0.54 | -0.06/+0.03/-0.03 |
| frl_apartment_indoor_plant_02-016 | frl_apartment_indoor_plant_02 | other/plant | 163 | 0.152 | 0.73 | +0.09/-0.22/-0.54 |
| frl_apartment_cloth_03-104 | frl_apartment_cloth_03 | other/sofa | 390 | 0.168 | 10.32 | +1.04/+0.85/+0.32 |
| frl_apartment_lamp_02-101 | frl_apartment_lamp_02 | table/- | 505 | 0.302 | -35.43 | +1.04/+0.62/+0.45 |
| frl_apartment_bike_01-001 | frl_apartment_bike_01 | other/sofa | 302 | 0.379 | 23.25 | +0.28/+0.07/-0.12 |
| frl_apartment_beanbag-098 | frl_apartment_beanbag | other/sofa | 370 | 0.423 | -42.38 | +0.55/-0.38/-0.09 |
| frl_apartment_indoor_plant_01-058 | frl_apartment_indoor_plant_01 | chair/- | 15 | 0.43 | 0.21 | -0.18/-0.44/-0.38 |
| frl_apartment_chair_04-055 | frl_apartment_chair_04 | other/cabinet | 516 | 0.543 | 0.49 | +1.20/+0.21/+0.79 |
| frl_apartment_cushion_03-010 | frl_apartment_cushion_03 | chair/- | 17 | 0.554 | 5.98 | +0.04/-0.32/+0.47 |
| frl_apartment_beanbag-099 | frl_apartment_beanbag | other/sofa | 77 | 0.588 | 13.63 | +0.21/-0.80/-0.04 |

ablation wall-removal off: clusters 15, matched 8, FA 1, over 0, centre median 0.401 m

eps/min_samples sensitivity:

| eps | min_samples | clusters | matched | class_correct | centre median (m) | FA | over | under |
|---|---|---|---|---|---|---|---|---|
| 0.08 | 3 | 25 | 11 | 7 | 0.387 | 8 | 4 | 6 |
| 0.08 | 5 | 26 | 11 | 7 | 0.481 | 9 | 5 | 7 |
| 0.08 | 10 | 21 | 13 | 7 | 0.302 | 3 | 14 | 9 |
| 0.1 | 3 | 22 | 11 | 6 | 0.379 | 5 | 4 | 7 |
| 0.1 | 5 | 21 | 10 | 6 | 0.448 | 5 | 4 | 7 |
| 0.1 | 10 | 17 | 9 | 6 | 0.302 | 2 | 0 | 6 |
| 0.12 | 3 | 18 | 11 | 6 | 0.423 | 1 | 3 | 7 |
| 0.12 | 5 | 16 | 10 | 6 | 0.401 | 1 | 1 | 6 |
| 0.12 | 10 | 19 | 10 | 7 | 0.430 | 3 | 3 | 7 |
| 0.15 | 3 | 19 | 12 | 8 | 0.358 | 1 | 4 | 8 |
| 0.15 | 5 | 17 | 11 | 8 | 0.337 | 1 | 3 | 7 |
| 0.15 | 10 | 17 | 8 | 6 | 0.319 | 4 | 1 | 5 |
| 0.2 | 3 | 20 | 13 | 9 | 0.302 | 2 | 5 | 10 |
| 0.2 | 5 | 19 | 13 | 9 | 0.302 | 2 | 4 | 10 |
| 0.2 | 10 | 15 | 10 | 8 | 0.340 | 2 | 3 | 7 |

OBB method comparison (same clusters):

- minAreaRect |yaw err|: median 8.15 / max 42.38 deg
- PCA |yaw err|: median 11.74 / max 31.08 deg
- minAreaRect |L err| median 0.243 m; PCA |L err| median 0.241 m

| id | rect yaw err | pca yaw err | rect L/W err | pca L/W err |
|---|---|---|---|---|
| frl_apartment_bin_02-003 | 0.54 | 31.08 | -0.06/+0.03 | +0.00/+0.14 |
| frl_apartment_indoor_plant_02-016 | 0.73 | 2.49 | +0.09/-0.22 | +0.09/-0.22 |
| frl_apartment_cloth_03-104 | 10.32 | 7.64 | +1.04/+0.85 | +0.96/+0.96 |
| frl_apartment_lamp_02-101 | 35.43 | 18.08 | +1.04/+0.62 | +1.19/+0.86 |
| frl_apartment_bike_01-001 | 23.25 | 16.63 | +0.28/+0.07 | +0.28/+0.08 |
| frl_apartment_beanbag-098 | 42.38 | 25.18 | +0.55/-0.38 | +0.43/-0.20 |
| frl_apartment_indoor_plant_01-058 | 0.21 | 1.02 | -0.18/-0.44 | -0.18/-0.44 |
| frl_apartment_chair_04-055 | 0.49 | 10.87 | +1.20/+0.21 | +1.14/+0.27 |
| frl_apartment_cushion_03-010 | 5.98 | 12.61 | +0.04/-0.32 | +0.04/-0.34 |
| frl_apartment_beanbag-099 | 13.63 | 5.46 | +0.21/-0.80 | +0.20/-0.85 |

