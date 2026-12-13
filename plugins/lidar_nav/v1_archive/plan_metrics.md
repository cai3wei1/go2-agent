# bench_plan.py 输出（自动生成，数字与 out/plan_metrics.json 一致）

- generated_at: 2026-12-13 16:25:15
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_plan.py --dataset all`
- validation: paths are checked against apps/sim ground-truth boxes (SimObject.boxes() + Wall.boxes()), NOT against the map
- start_truth [1.8, 1.7] (truth clearance 0.9 m, closest wall:wall)

## clean

- grid: 95x65 @ 0.1 m; known 5400, unknown 775, occupied 755, free 2398
- inflation 0.45 m; wall bbox [-4.5, 4.45, -3.0, 2.95]
- start_map [1.8, 1.7] state free

### coordinate goals

- success: **4/5** (0.8)
- ratio: median **1.015**, max 1.039, p90 1.036
- plan time: median 0.63 ms, p90 5.288 ms, max 7.62 ms
- map clearance: min 0.5 m, median 0.618 m, map-clearance violations 0
- TRUTH clearance: min 0.387 m, median 0.569 m, clearance violations 1, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| [-3.0, -1.0] | 0.387 | part:table |

| failure goal | reason | goal_state |
|---|---|---|
| [3.2, -2.0] | no_path | free |

### object goals

- success: **5/5** (1.0)
- ratio: median **1.0**, max 1.099, p90 1.091
- plan time: median 0.23 ms, p90 1.44 ms, max 2.02 ms
- map clearance: min 0.5 m, median 0.608 m, map-clearance violations 0
- TRUTH clearance: min 0.343 m, median 0.474 m, clearance violations 1, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| table | 0.343 | part:table |

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | True | ok | {'id': 'obj-0011', 'kind': 'table', 'center': [-1.74, 0.95]} |
| box | True | ok | {'id': 'obj-0009', 'kind': 'cube', 'center': [2.46, -1.08]} |
| trash | True | ok | {'id': 'obj-0008', 'kind': 'other', 'center': [2.83, 1.82]} |
| plant | True | ok | {'id': 'obj-0003', 'kind': 'other', 'center': [0.13, 2.16]} |
| cabinet | True | ok | {'id': 'obj-0001', 'kind': 'other', 'center': [4.02, 0.4]} |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 0, "n": 0, "success": 0, "note": "semantic map had no unmatched entries"}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | True | ok | 1.0 | 1.476 |
| [2.5, 0.5] | True | ok | 1.034 | 1.436 |
| [3.2, -2.0] | False | no_path | None | None |
| [0.5, -1.0] | True | ok | 1.024 | 3.067 |
| [-3.0, -1.0] | True | ok | 1.0 | 5.507 |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 4/5 | 1.011 | 1.023 | 0.585 | 0 |
| 0.45 | 4/5 | 1.015 | 1.039 | 0.618 | 1 |
| 0.48 | 4/5 | 1.015 | 1.039 | 0.618 | 1 |
| 0.50 | 4/5 | 1.026 | 1.07 | 0.627 | 1 |

## drift

- grid: 107x68 @ 0.1 m; known 6363, unknown 913, occupied 1260, free 1904
- inflation 0.45 m; wall bbox [-5.05, 5.05, -3.15, 3.15]
- start_map [1.832, 1.674] state free

### coordinate goals

- success: **3/5** (0.6)
- ratio: median **1.06**, max 1.086, p90 1.081
- plan time: median 1.42 ms, p90 5.232 ms, max 5.3 ms
- map clearance: min 0.5 m, median 0.539 m, map-clearance violations 0
- TRUTH clearance: min 0.09 m, median 0.592 m, clearance violations 1, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| [-3.0, -1.0] | 0.09 | part:table |

| failure goal | reason | goal_state |
|---|---|---|
| [2.5, 0.5] | no_path | free |
| [3.2, -2.0] | no_path | free |

### object goals

- success: **5/5** (1.0)
- ratio: median **1.027**, max 1.083, p90 1.065
- plan time: median 0.29 ms, p90 1.06 ms, max 1.56 ms
- map clearance: min 0.5 m, median 0.51 m, map-clearance violations 0
- TRUTH clearance: min 0.508 m, median 0.608 m, clearance violations 0, true collisions 0

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | False | object_not_found | None |
| box | False | object_not_found | None |
| trash | True | ok | {'id': 'obj-0011', 'kind': 'other', 'center': [2.92, 1.65]} |
| plant | True | ok | {'id': 'obj-0003', 'kind': 'other', 'center': [0.25, 2.28]} |
| cabinet | True | ok | {'id': 'obj-0001', 'kind': 'other', 'center': [3.92, 0.27]} |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 4, "removed_ids": ["obj-0015", "obj-0027", "obj-0033", "obj-0034"], "n": 5, "success": 3, "success_rate": 0.6, "ratio_median": 1.06, "truth_violations": 1, "failures": [{"goal": [2.5, 0.5], "reason": "no_path", "goal_map": [2.48, 0.45], "goal_state": "free"}, {"goal": [3.2, -2.0], "reason": "no_path", "goal_map": [3.09, -2.08], "goal_state": "free"}]}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | True | ok | 1.0 | 1.476 |
| [2.5, 0.5] | False | no_path | None | None |
| [3.2, -2.0] | False | no_path | None | None |
| [0.5, -1.0] | True | ok | 1.078 | 3.231 |
| [-3.0, -1.0] | True | ok | 1.08 | 5.948 |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 3/5 | 1.0 | 1.064 | 0.5 | 0 |
| 0.45 | 3/5 | 1.06 | 1.086 | 0.539 | 1 |
| 0.48 | 3/5 | 1.06 | 1.086 | 0.539 | 1 |
| 0.50 | 3/5 | 1.002 | 1.049 | 0.632 | 1 |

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

{"paths_smoothed": 12, "map_clearance_violations_after_smoothing": 0, "ok": true}

