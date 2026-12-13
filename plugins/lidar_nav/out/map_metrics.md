# bench_map.py 输出（自动生成，数字与 out/map_metrics.json 一致）

- generated_at: 2026-12-14 04:49:11
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_map.py --dataset all`

## clean

- frames: 10
- map entries total/confirmed: 16 / 16 (tentative 0)
- truth with entry: 14/10; missed: ['frl_apartment_basket-000', 'frl_apartment_bin_01-002', 'frl_apartment_bin_03-004', 'frl_apartment_clock-006', 'frl_apartment_stool_02-007', 'frl_apartment_chair_05-008', 'frl_apartment_chair_05-009', 'frl_apartment_sofa-011', 'frl_apartment_cushion_03-012', 'frl_apartment_cushion_03-013', 'frl_apartment_table_04-014', 'frl_apartment_indoor_plant_02-015', 'frl_apartment_rug_01-017', 'frl_apartment_rug_02-018', 'frl_apartment_table_03-019', 'frl_apartment_cushion_01-020', 'frl_apartment_chair_01-021', 'frl_apartment_chair_01-022', 'frl_apartment_towel-023', 'frl_apartment_lamp_01-024', 'frl_apartment_stool_02-025', 'frl_apartment_remote-control_01-026', 'frl_apartment_remote-control_01-027', 'frl_apartment_tv_object-028', 'frl_apartment_tv_screen-029', 'frl_apartment_wall_cabinet_02-030', 'frl_apartment_picture_04-031', 'frl_apartment_book_02-032', 'frl_apartment_book_03-033', 'frl_apartment_book_04-034', 'frl_apartment_book_06-035', 'frl_apartment_book_05-036', 'frl_apartment_book_01-037', 'frl_apartment_book_05-038', 'frl_apartment_book_01-039', 'frl_apartment_book_01-040', 'frl_apartment_book_01-041', 'frl_apartment_book_05-042', 'frl_apartment_book_02-043', 'frl_apartment_book_06-044', 'frl_apartment_book_04-045', 'frl_apartment_book_04-046', 'frl_apartment_book_03-047', 'frl_apartment_book_03-048', 'frl_apartment_table_02-049', 'frl_apartment_bowl_07-050', 'frl_apartment_pan_01-052', 'frl_apartment_kitchen_utensil_01-053', 'frl_apartment_choppingboard_02-054', 'frl_apartment_chair_04-056', 'frl_apartment_mat-057', 'frl_apartment_table_01-059', 'frl_apartment_monitor-060', 'frl_apartment_plate_01-062', 'frl_apartment_cup_03-063', 'frl_apartment_cup_01-064', 'frl_apartment_plate_02-065', 'frl_apartment_bowl_06-066', 'frl_apartment_cup_02-067', 'frl_apartment_sponge_dish-068', 'frl_apartment_kitchen_utensil_02-069', 'frl_apartment_small_appliance_01-070', 'frl_apartment_kitchen_utensil_04-071', 'frl_apartment_kitchen_utensil_03-072', 'frl_apartment_kitchen_utensil_03-073', 'frl_apartment_kitchen_utensil_03-074', 'frl_apartment_kitchen_utensil_03-075', 'frl_apartment_kitchen_utensil_03-076', 'frl_apartment_kitchen_utensil_03-077', 'frl_apartment_kitchen_utensil_03-078', 'frl_apartment_kitchen_utensil_03-079', 'frl_apartment_kitchen_utensil_06-080', 'frl_apartment_choppingboard_02-081', 'frl_apartment_picture_03-082', 'frl_apartment_knifeblock-083', 'frl_apartment_kitchen_utensil_08-084', 'frl_apartment_kitchen_utensil_09-085', 'frl_apartment_small_appliance_02-086', 'frl_apartment_setupbox-087', 'frl_apartment_handbag-089', 'frl_apartment_rack_01-090', 'frl_apartment_umbrella-091', 'frl_apartment_shoe_01-092', 'frl_apartment_shoe_02-093', 'frl_apartment_shoe_03-094', 'frl_apartment_shoe_04-095', 'frl_apartment_picture_01-097', 'frl_apartment_lamp_02-101', 'frl_apartment_lamp_02-102', 'frl_apartment_cloth_01-103', 'frl_apartment_cloth_03-104', 'frl_apartment_shoebox_01-105', 'frl_apartment_monitor_stand-106', 'frl_apartment_box-107', 'frl_apartment_box-108', 'frl_apartment_book_01-109', 'frl_apartment_book_01-110', 'frl_apartment_book_01-111', 'frl_apartment_tvstand-112']
- duplicate-entry rate: 0.025 (truth ids ['frl_apartment_cloth_01-103']); extra entries 1
- wrong-merge rate: 0.438 (entries ['obj-0011', 'obj-0017', 'obj-0021', 'obj-0032', 'obj-0034', 'obj-0043', 'obj-0044'])
- unmatched entries: 3 (rate 0.188)
- map centre error mean/median/p90/max: 0.337 / 0.324 / 0.571 / 0.581 m
- map |L|/|W|/|H| median: 0.219 / 0.333 / 0.4 m
- map yaw |err| reliable: n=8 median=7.279 max=35.725 deg
- map class accuracy: 0.643 (9/14)
- reference single-pass: matched 10, centre median 0.401 m, |L|/|W|/|H| median 0.243 / 0.35 / 0.349 m
- dynamics: skipped (no object with id 'trash' in this scene)
- persistence: entries 29, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| frl_apartment_picture_02-088 | obj-0034 | chair | confirmed | 3 | 0.059 | -2.51 | -0.01/+0.01/+0.49 |
| frl_apartment_bin_02-003 | obj-0011 | chair | confirmed | 9 | 0.1 | -0.63 | -0.12/+0.03/-0.03 |
| frl_apartment_camera_02-061 | obj-0021 | other | confirmed | 8 | 0.136 | -0.65 | +0.26/+0.06/+0.42 |
| frl_apartment_cloth_02-096 | obj-0032 | other | confirmed | 5 | 0.15 | 12.05 | +0.91/+0.94/-0.17 |
| frl_apartment_kitchen_utensil_05-051 | obj-0017 | table | confirmed | 8 | 0.168 | -17.67 | +1.12/+0.51/+0.72 |
| frl_apartment_wall_cabinet_01-005 | obj-0044 | other | confirmed | 3 | 0.199 | -2.26 | -0.17/-0.33/-0.80 |
| frl_apartment_indoor_plant_02-016 | obj-0004 | other | confirmed | 7 | 0.273 | 14.65* | +0.05/-0.33/-0.66 |
| frl_apartment_bike_01-001 | obj-0039 | other | confirmed | 4 | 0.374 | 20.41 | +0.28/+0.02/-0.13 |
| frl_apartment_indoor_plant_01-058 | obj-0024 | chair | confirmed | 7 | 0.428 | -0.13* | -0.18/-0.44/-0.38 |
| frl_apartment_bike_02-100 | obj-0030 | other | confirmed | 5 | 0.555 | -35.73 | +0.41/+0.53/-0.12 |
| frl_apartment_cushion_03-010 | obj-0043 | chair | confirmed | 4 | 0.556 | 5.81* | +0.04/-0.33/+0.47 |
| frl_apartment_chair_04-055 | obj-0016 | other | confirmed | 8 | 0.558 | -0.18* | +1.14/+0.20/+0.84 |
| frl_apartment_beanbag-099 | obj-0042 | other | confirmed | 4 | 0.576 | 13.11* | +0.13/-0.80/-0.04 |
| frl_apartment_beanbag-098 | obj-0038 | other | confirmed | 4 | 0.581 | 42.4* | +0.76/-0.44/-0.07 |

## drift

- frames: 10
- map entries total/confirmed: 13 / 13 (tentative 1)
- truth with entry: 3/10; missed: ['frl_apartment_basket-000', 'frl_apartment_bike_01-001', 'frl_apartment_bin_01-002', 'frl_apartment_bin_02-003', 'frl_apartment_bin_03-004', 'frl_apartment_wall_cabinet_01-005', 'frl_apartment_clock-006', 'frl_apartment_stool_02-007', 'frl_apartment_chair_05-008', 'frl_apartment_chair_05-009', 'frl_apartment_cushion_03-010', 'frl_apartment_sofa-011', 'frl_apartment_cushion_03-012', 'frl_apartment_cushion_03-013', 'frl_apartment_table_04-014', 'frl_apartment_indoor_plant_02-015', 'frl_apartment_indoor_plant_02-016', 'frl_apartment_rug_01-017', 'frl_apartment_rug_02-018', 'frl_apartment_table_03-019', 'frl_apartment_cushion_01-020', 'frl_apartment_chair_01-021', 'frl_apartment_chair_01-022', 'frl_apartment_towel-023', 'frl_apartment_lamp_01-024', 'frl_apartment_stool_02-025', 'frl_apartment_remote-control_01-026', 'frl_apartment_remote-control_01-027', 'frl_apartment_tv_object-028', 'frl_apartment_tv_screen-029', 'frl_apartment_wall_cabinet_02-030', 'frl_apartment_picture_04-031', 'frl_apartment_book_02-032', 'frl_apartment_book_03-033', 'frl_apartment_book_04-034', 'frl_apartment_book_06-035', 'frl_apartment_book_05-036', 'frl_apartment_book_01-037', 'frl_apartment_book_05-038', 'frl_apartment_book_01-039', 'frl_apartment_book_01-040', 'frl_apartment_book_01-041', 'frl_apartment_book_05-042', 'frl_apartment_book_02-043', 'frl_apartment_book_06-044', 'frl_apartment_book_04-045', 'frl_apartment_book_04-046', 'frl_apartment_book_03-047', 'frl_apartment_book_03-048', 'frl_apartment_table_02-049', 'frl_apartment_bowl_07-050', 'frl_apartment_kitchen_utensil_05-051', 'frl_apartment_pan_01-052', 'frl_apartment_kitchen_utensil_01-053', 'frl_apartment_choppingboard_02-054', 'frl_apartment_chair_04-056', 'frl_apartment_indoor_plant_01-058', 'frl_apartment_table_01-059', 'frl_apartment_monitor-060', 'frl_apartment_camera_02-061', 'frl_apartment_plate_01-062', 'frl_apartment_cup_03-063', 'frl_apartment_cup_01-064', 'frl_apartment_plate_02-065', 'frl_apartment_bowl_06-066', 'frl_apartment_cup_02-067', 'frl_apartment_sponge_dish-068', 'frl_apartment_kitchen_utensil_02-069', 'frl_apartment_small_appliance_01-070', 'frl_apartment_kitchen_utensil_04-071', 'frl_apartment_kitchen_utensil_03-072', 'frl_apartment_kitchen_utensil_03-073', 'frl_apartment_kitchen_utensil_03-074', 'frl_apartment_kitchen_utensil_03-075', 'frl_apartment_kitchen_utensil_03-076', 'frl_apartment_kitchen_utensil_03-077', 'frl_apartment_kitchen_utensil_03-078', 'frl_apartment_kitchen_utensil_03-079', 'frl_apartment_kitchen_utensil_06-080', 'frl_apartment_choppingboard_02-081', 'frl_apartment_picture_03-082', 'frl_apartment_knifeblock-083', 'frl_apartment_kitchen_utensil_08-084', 'frl_apartment_kitchen_utensil_09-085', 'frl_apartment_small_appliance_02-086', 'frl_apartment_setupbox-087', 'frl_apartment_picture_02-088', 'frl_apartment_handbag-089', 'frl_apartment_rack_01-090', 'frl_apartment_umbrella-091', 'frl_apartment_shoe_01-092', 'frl_apartment_shoe_02-093', 'frl_apartment_shoe_03-094', 'frl_apartment_shoe_04-095', 'frl_apartment_cloth_02-096', 'frl_apartment_picture_01-097', 'frl_apartment_beanbag-098', 'frl_apartment_beanbag-099', 'frl_apartment_bike_02-100', 'frl_apartment_lamp_02-101', 'frl_apartment_cloth_01-103', 'frl_apartment_cloth_03-104', 'frl_apartment_shoebox_01-105', 'frl_apartment_monitor_stand-106', 'frl_apartment_box-107', 'frl_apartment_box-108', 'frl_apartment_book_01-109', 'frl_apartment_book_01-110', 'frl_apartment_book_01-111', 'frl_apartment_tvstand-112']
- duplicate-entry rate: 0.143 (truth ids ['frl_apartment_rug_01-017']); extra entries 1
- wrong-merge rate: 0.077 (entries ['obj-0020'])
- unmatched entries: 9 (rate 0.692)
- map centre error mean/median/p90/max: 0.136 / 0.115 / 0.211 / 0.234 m
- map |L|/|W|/|H| median: 0.726 / 0.157 / 0.404 m
- map yaw |err| reliable: n=1 median=37.085 max=37.085 deg
- map class accuracy: 0.333 (1/3)
- reference single-pass: matched 3, centre median 0.164 m, |L|/|W|/|H| median 0.593 / 0.114 / 0.588 m
- dynamics: skipped (no object with id 'trash' in this scene)
- persistence: entries 18, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| frl_apartment_lamp_02-102 | obj-0020 | table | confirmed | 6 | 0.058 | -27.43* | +0.73/-0.06/+0.40 |
| frl_apartment_chair_04-055 | obj-0005 | other | confirmed | 9 | 0.115 | -43.39* | +0.88/+0.16/+0.27 |
| frl_apartment_mat-057 | obj-0004 | table | confirmed | 10 | 0.234 | 37.09 | +0.34/+0.21/+0.75 |

## query performance

- entries: 1000

| query | median (us) | p90 (us) | max (us) |
|---|---|---|---|
| query_all | 53.87 | 78.25 | 855.08 |
| query_near | 62.86 | 77.03 | 339.37 |
| query_by_kind | 46.33 | 76.12 | 424.99 |
| query_at | 213.23 | 238.86 | 871.67 |
| nearest | 59.92 | 69.85 | 403.45 |

## persistence 1000-entry round-trip

{"schema": 1, "saved": "_map_roundtrip.json", "entries": 1000, "reloaded_entries": 1000, "ids_match": true, "max_center_diff_m": 0.000695}

