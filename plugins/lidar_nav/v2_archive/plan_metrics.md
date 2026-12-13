# bench_plan.py 输出（自动生成，数字与 out/plan_metrics.json 一致）

- generated_at: 2026-12-13 16:39:53
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_plan.py --dataset all`
- validation: paths are checked against apps/sim ground-truth boxes (SimObject.boxes() + Wall.boxes()), NOT against the map
- start_truth [1.8, 1.7] (truth clearance 0.9 m, closest wall:wall)

## clean

- grid: 95x65 @ 0.1 m; known 5400, unknown 775, occupied 852, free 2255
- inflation 0.45 m; wall bbox [-4.5, 4.45, -3.0, 2.95]
- start_map [1.8, 1.7] state free

### coordinate goals

- success: **4/5** (0.8)
- ratio: median **1.015**, max 1.039, p90 1.036
- plan time: median 0.19 ms, p90 1.624 ms, max 2.36 ms
- map clearance: min 0.5 m, median 0.574 m, map-clearance violations 0
- TRUTH clearance: min 0.387 m, median 0.568 m, clearance violations 1, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| [-3.0, -1.0] | 0.387 | part:table |

| failure goal | reason | goal_state |
|---|---|---|
| [3.2, -2.0] | goal_blocked | inflated |

### object goals

- success: **5/5** (1.0)
- ratio: median **1.0**, max 1.075, p90 1.073
- plan time: median 0.31 ms, p90 1.076 ms, max 1.58 ms
- map clearance: min 0.5 m, median 0.608 m, map-clearance violations 0
- TRUTH clearance: min 0.481 m, median 0.543 m, clearance violations 0, true collisions 0

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | True | ok | {'id': 'obj-0022', 'kind': 'table', 'center': [-0.85, 1.1]} |
| box | True | ok | {'id': 'obj-0004', 'kind': 'cube', 'center': [2.41, -1.08]} |
| trash | True | ok | {'id': 'obj-0003', 'kind': 'other', 'center': [2.85, 1.84]} |
| plant | True | ok | {'id': 'obj-0002', 'kind': 'other', 'center': [0.13, 2.16]} |
| cabinet | True | ok | {'id': 'obj-0001', 'kind': 'other', 'center': [4.03, 0.4]} |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 0, "n": 0, "success": 0, "note": "semantic map had no unmatched entries"}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | True | ok | 1.0 | 1.476 |
| [2.5, 0.5] | True | ok | 1.034 | 1.436 |
| [3.2, -2.0] | False | goal_blocked | None | None |
| [0.5, -1.0] | True | ok | 1.022 | 3.062 |
| [-3.0, -1.0] | True | ok | 1.0 | 5.507 |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 5/5 | 1.022 | 1.089 | 0.5 | 0 |
| 0.45 | 4/5 | 1.015 | 1.039 | 0.574 | 1 |
| 0.48 | 4/5 | 1.015 | 1.039 | 0.574 | 1 |
| 0.50 | 4/5 | 1.026 | 1.07 | 0.632 | 1 |

## drift

- grid: 104x68 @ 0.1 m; known 6237, unknown 835, occupied 1207, free 1923
- inflation 0.45 m; wall bbox [-5.1, 4.8, -3.15, 3.15]
- start_map [1.856, 1.661] state free

### coordinate goals

- success: **3/5** (0.6)
- ratio: median **1.08**, max 1.083, p90 1.082
- plan time: median 1.67 ms, p90 5.42 ms, max 5.56 ms
- map clearance: min 0.5 m, median 0.539 m, map-clearance violations 0
- TRUTH clearance: min 0.055 m, median 0.65 m, clearance violations 1, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| [-3.0, -1.0] | 0.055 | part:table |

| failure goal | reason | goal_state |
|---|---|---|
| [2.5, 0.5] | no_path | free |
| [3.2, -2.0] | no_path | free |

### object goals

- success: **4/5** (0.8)
- ratio: median **1.004**, max 1.11, p90 1.08
- plan time: median 0.21 ms, p90 1.018 ms, max 1.51 ms
- map clearance: min 0.5 m, median 0.55 m, map-clearance violations 0
- TRUTH clearance: min 0.507 m, median 0.564 m, clearance violations 0, true collisions 0

| failure goal | reason | goal_state |
|---|---|---|
| cabinet | no_reachable_standoff | None |

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | True | ok | {'id': 'obj-0017', 'kind': 'table', 'center': [-2.04, 0.74]} |
| box | True | ok | {'id': 'obj-0005', 'kind': 'cube', 'center': [2.31, -1.04]} |
| trash | True | ok | {'id': 'obj-0035', 'kind': 'chair', 'center': [2.94, 1.62]} |
| plant | True | ok | {'id': 'obj-0006', 'kind': 'other', 'center': [-4.06, -1.72]} |
| cabinet | False | no_reachable_standoff | None |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 0, "n": 0, "success": 0, "note": "semantic map had no unmatched entries"}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | True | ok | 1.0 | 1.476 |
| [2.5, 0.5] | False | no_path | None | None |
| [3.2, -2.0] | False | no_path | None | None |
| [0.5, -1.0] | True | ok | 1.023 | 3.065 |
| [-3.0, -1.0] | True | ok | 1.083 | 5.965 |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 3/5 | 1.033 | 1.083 | 0.447 | 1 |
| 0.45 | 3/5 | 1.08 | 1.083 | 0.539 | 1 |
| 0.48 | 3/5 | 1.08 | 1.083 | 0.539 | 1 |
| 0.50 | 3/5 | 1.069 | 1.083 | 0.583 | 1 |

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

{"paths_smoothed": 11, "map_clearance_violations_after_smoothing": 0, "ok": true}

