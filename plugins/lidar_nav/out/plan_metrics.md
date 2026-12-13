# bench_plan.py 输出（自动生成，数字与 out/plan_metrics.json 一致）

- generated_at: 2026-12-13 18:28:17
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_plan.py --dataset all`
- validation: paths are checked against apps/sim ground-truth boxes (SimObject.boxes() + Wall.boxes()), NOT against the map
- start_truth [1.8, 1.7] (truth clearance 0.9 m, closest wall:wall)

## clean

- grid: 95x65 @ 0.1 m; known 5310, unknown 865, occupied 857, free 2384
- inflation 0.45 m; wall bbox [-4.5, 4.45, -2.95, 2.95]
- start_map [1.8, 1.7] state free

### coordinate goals

- success: **4/5** (0.8)
- ratio: median **1.031**, max 1.076, p90 1.067
- plan time: median 0.5 ms, p90 4.354 ms, max 6.43 ms
- map clearance: min 0.5 m, median 0.519 m, map-clearance violations 0
- TRUTH clearance: min 0.215 m, median 0.563 m, clearance violations 1, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| [-3.0, -1.0] | 0.215 | part:table |

| failure goal | reason | goal_state |
|---|---|---|
| [3.2, -2.0] | no_path | free |

### object goals

- success: **5/5** (1.0)
- ratio: median **1.0**, max 1.095, p90 1.081
- plan time: median 0.2 ms, p90 0.89 ms, max 1.27 ms
- map clearance: min 0.5 m, median 0.566 m, map-clearance violations 0
- TRUTH clearance: min 0.453 m, median 0.534 m, clearance violations 0, true collisions 0

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | False | object_not_found | None |
| box | True | ok | {'id': 'obj-0016', 'kind': 'cube', 'center': [2.46, -1.06]} |
| trash | True | ok | {'id': 'obj-0003', 'kind': 'other', 'center': [2.82, 1.82]} |
| plant | True | ok | {'id': 'obj-0012', 'kind': 'other', 'center': [0.11, 2.19]} |
| cabinet | False | object_not_found | None |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 0, "n": 0, "success": 0, "note": "semantic map had no unmatched entries"}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | True | ok | 1.0 | 1.476 |
| [2.5, 0.5] | True | ok | 1.019 | 1.415 |
| [3.2, -2.0] | False | no_path | None | None |
| [0.5, -1.0] | True | ok | 1.022 | 3.062 |
| [-3.0, -1.0] | True | ok | 1.001 | 5.512 |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 4/5 | 1.0 | 1.041 | 0.5 | 0 |
| 0.45 | 4/5 | 1.031 | 1.076 | 0.519 | 1 |
| 0.48 | 4/5 | 1.031 | 1.076 | 0.519 | 1 |
| 0.50 | 4/5 | 1.044 | 1.076 | 0.561 | 1 |

## drift

- grid: 97x65 @ 0.1 m; known 5460, unknown 845, occupied 737, free 2294
- inflation 0.45 m; wall bbox [-4.55, 4.55, -2.95, 3.0]
- start_map [1.796, 1.671] state free

### coordinate goals

- success: **4/5** (0.8)
- ratio: median **1.012**, max 1.055, p90 1.046
- plan time: median 0.5 ms, p90 4.786 ms, max 7.13 ms
- map clearance: min 0.5 m, median 0.561 m, map-clearance violations 0
- TRUTH clearance: min 0.394 m, median 0.598 m, clearance violations 1, true collisions 0

| truth violation | min clearance | closest |
|---|---|---|
| [-3.0, -1.0] | 0.394 | part:table |

| failure goal | reason | goal_state |
|---|---|---|
| [3.2, -2.0] | no_path | free |

### object goals

- success: **5/5** (1.0)
- ratio: median **1.0**, max 1.063, p90 1.061
- plan time: median 0.17 ms, p90 0.894 ms, max 1.31 ms
- map clearance: min 0.5 m, median 0.583 m, map-clearance violations 0
- TRUTH clearance: min 0.457 m, median 0.534 m, clearance violations 0, true collisions 0

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | True | ok | {'id': 'obj-0024', 'kind': 'table', 'center': [-2.23, 1.07]} |
| box | True | ok | {'id': 'obj-0013', 'kind': 'cube', 'center': [2.45, -1.06]} |
| trash | True | ok | {'id': 'obj-0002', 'kind': 'other', 'center': [2.84, 1.8]} |
| plant | True | ok | {'id': 'obj-0003', 'kind': 'other', 'center': [3.93, 0.37]} |
| cabinet | True | ok | {'id': 'obj-0018', 'kind': 'other', 'center': [1.73, -2.24]} |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 5, "removed_ids": ["obj-0009", "obj-0018", "obj-0045", "obj-0046", "obj-0050"], "n": 5, "success": 4, "success_rate": 0.8, "ratio_median": 1.012, "truth_violations": 1, "failures": [{"goal": [3.2, -2.0], "reason": "no_path", "goal_map": [3.15, -2.05], "goal_state": "free"}]}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [0.5, 1.0] | True | ok | 1.0 | 1.476 |
| [2.5, 0.5] | True | ok | 1.03 | 1.431 |
| [3.2, -2.0] | False | no_path | None | None |
| [0.5, -1.0] | True | ok | 1.028 | 3.081 |
| [-3.0, -1.0] | True | ok | 1.074 | 5.916 |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 5/5 | 1.013 | 1.102 | 0.5 | 0 |
| 0.45 | 4/5 | 1.012 | 1.055 | 0.561 | 1 |
| 0.48 | 4/5 | 1.012 | 1.055 | 0.561 | 1 |
| 0.50 | 4/5 | 1.022 | 1.095 | 0.583 | 1 |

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

{"paths_smoothed": 15, "map_clearance_violations_after_smoothing": 0, "ok": true}

