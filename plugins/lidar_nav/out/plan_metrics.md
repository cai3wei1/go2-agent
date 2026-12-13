# bench_plan.py 输出（自动生成，数字与 out/plan_metrics.json 一致）

- generated_at: 2026-12-13 16:55:56
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_plan.py --dataset all`
- validation: paths are checked against apps/sim ground-truth boxes (SimObject.boxes() + Wall.boxes()), NOT against the map
- start_truth [1.8, 1.7] (truth clearance 0.9 m, closest wall:wall)

## clean

- grid: 95x65 @ 0.1 m; known 5400, unknown 775, occupied 642, free 2598
- inflation 0.45 m; wall bbox [-4.5, 4.45, -3.0, 2.95]
- start_map [1.8, 1.7] state free

### coordinate goals

- success: **4/5** (0.8)
- ratio: median **1.01**, max 1.033, p90 1.029
- plan time: median 0.2 ms, p90 0.614 ms, max 0.71 ms
- map clearance: min 0.5 m, median 0.539 m, map-clearance violations 0
- TRUTH clearance: min 0.37 m, median 0.479 m, clearance violations 2, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| [2.5, 0.5] | 0.402 | wall:wall |
| [3.2, -2.0] | 0.37 | wall:wall |

| failure goal | reason | goal_state |
|---|---|---|
| [-3.0, -1.0] | goal_blocked | inflated |

### object goals

- success: **4/5** (0.8)
- ratio: median **1.002**, max 1.024, p90 1.018
- plan time: median 0.2 ms, p90 1.286 ms, max 1.99 ms
- map clearance: min 0.5 m, median 0.587 m, map-clearance violations 0
- TRUTH clearance: min 0.357 m, median 0.536 m, clearance violations 2, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| box | 0.371 | wall:wall |
| plant | 0.357 | part:table |

| failure goal | reason | goal_state |
|---|---|---|
| cabinet | object_not_in_map | None |

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | True | ok | {'id': 'obj-0034', 'kind': 'table', 'center': [1.9, -0.15]} |
| box | True | ok | {'id': 'obj-0017', 'kind': 'cube', 'center': [2.46, -1.05]} |
| trash | True | ok | {'id': 'obj-0003', 'kind': 'other', 'center': [2.82, 1.83]} |
| plant | True | ok | {'id': 'obj-0010', 'kind': 'other', 'center': [0.11, 2.19]} |
| cabinet | True | ok | {'id': 'obj-0015', 'kind': 'other', 'center': [1.8, -2.02]} |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 4, "removed_ids": ["obj-0007", "obj-0015", "obj-0023", "obj-0034"], "n": 5, "success": 5, "success_rate": 1.0, "ratio_median": 1.0, "truth_violations": 3, "failures": []}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | True | ok | 1.0 | 1.476 |
| [2.5, 0.5] | True | ok | 1.0 | 1.389 |
| [3.2, -2.0] | True | ok | 1.026 | 4.058 |
| [0.5, -1.0] | True | ok | 1.013 | 3.035 |
| [-3.0, -1.0] | False | goal_blocked | None | None |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 4/5 | 1.007 | 1.041 | 0.519 | 1 |
| 0.45 | 4/5 | 1.01 | 1.033 | 0.539 | 2 |
| 0.48 | 4/5 | 1.01 | 1.033 | 0.539 | 2 |
| 0.50 | 4/5 | 1.015 | 1.058 | 0.585 | 2 |

## drift

- grid: 93x66 @ 0.1 m; known 5368, unknown 770, occupied 902, free 2639
- inflation 0.45 m; wall bbox [-4.1, 4.65, -2.95, 3.15]
- start_map [-3.6, -1.0] state free  (FALLBACK: primary [1.798, 1.71] was occupied)

### coordinate goals

- success: **3/5** (0.6)
- ratio: median **1.0**, max 1.0, p90 1.0
- plan time: median 0.1 ms, p90 1.116 ms, max 1.58 ms
- map clearance: min 0.6 m, median 0.721 m, map-clearance violations 0
- TRUTH clearance: min 0.0 m, median 0.668 m, clearance violations 1, true collisions 1

| truth violation | min clearance | closest |
|---|---|---|
| [3.2, -2.0] | 0.0 | wall:wall |

| failure goal | reason | goal_state |
|---|---|---|
| [0.5, 1.0] | goal_blocked | inflated |
| [2.5, 0.5] | goal_blocked | inflated |

### object goals

- success: **2/5** (0.4)
- ratio: median **1.008**, max 1.014, p90 1.013
- plan time: median 0.0 ms, p90 1.816 ms, max 1.88 ms
- map clearance: min 0.5 m, median 0.519 m, map-clearance violations 0
- TRUTH clearance: min 0.0 m, median 0.083 m, clearance violations 2, true collisions 1

| truth violation | min clearance | closest |
|---|---|---|
| trash | 0.165 | wall:wall |
| cabinet | 0.0 | wall:wall |

| failure goal | reason | goal_state |
|---|---|---|
| table | object_not_in_map | None |
| box | object_not_in_map | None |
| plant | object_not_in_map | None |

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | True | ok | {'id': 'obj-0064', 'kind': 'table', 'center': [-2.62, -3.15]} |
| box | True | ok | {'id': 'obj-0069', 'kind': 'cube', 'center': [0.74, 1.42]} |
| trash | True | ok | {'id': 'obj-0025', 'kind': 'chair', 'center': [-2.22, 0.91]} |
| plant | True | ok | {'id': 'obj-0070', 'kind': 'other', 'center': [-2.08, 2.85]} |
| cabinet | True | ok | {'id': 'obj-0009', 'kind': 'other', 'center': [-4.43, -2.78]} |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 13, "removed_ids": ["obj-0008", "obj-0009", "obj-0016", "obj-0024", "obj-0027", "obj-0029", "obj-0037", "obj-0038", "obj-0049", "obj-0050", "obj-0058", "obj-0064", "obj-0069"], "n": 5, "success": 5, "success_rate": 1.0, "ratio_median": 1.0, "truth_violations": 3, "failures": []}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | False | goal_blocked | None | None |
| [2.5, 0.5] | False | goal_blocked | None | None |
| [3.2, -2.0] | True | ok | 1.0 | 6.742 |
| [0.5, -1.0] | True | ok | 1.0 | 4.0 |
| [-3.0, -1.0] | True | ok | 1.0 | 0.536 |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 3/5 | 1.0 | 1.0 | 0.721 | 1 |
| 0.45 | 3/5 | 1.0 | 1.0 | 0.721 | 1 |
| 0.48 | 3/5 | 1.0 | 1.0 | 0.721 | 1 |
| 0.50 | 3/5 | 1.0 | 1.053 | 0.721 | 1 |

## truth-grid sensitivity (diagnosis, truth geometry as the map)

{"success": 5, "n": 5, "success_rate": 1.0, "failures": [], "note": "grid built from apps/sim truth (SimObject catalog footprint + Wall centerlines); diagnosis only, not used as a planning input"}

## failure-mode unit tests

| case | expected | got | ok |
|---|---|---|---|
| start_inside_inflation | start_blocked | start_blocked | True |
| goal_in_unknown | goal_unknown | goal_unknown | True |
| goal_inside_object | goal_occupied | goal_occupied | True |
| unreachable_goal | no_path | no_path | True |
| start_in_unknown | start_unknown | start_unknown | True |

## smoothing re-validation

{"paths_smoothed": 13, "map_clearance_violations_after_smoothing": 0, "ok": true}

