# bench_plan.py 输出（自动生成，数字与 out/plan_metrics.json 一致）

- generated_at: 2026-12-14 04:39:27
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_plan.py --dataset all`
- validation: paths are checked against apps/sim ground-truth boxes (SimObject.boxes() + Wall.boxes()), NOT against the map
- start_truth [1.8, 1.7] (truth clearance 0.0 m, closest wall:wall)

## clean

- grid: 55x118 @ 0.1 m; known 5488, unknown 1002, occupied 889, free 2740
- inflation 0.45 m; wall bbox [-2.55, 2.35, -8.16, 3.04]
- start_map [-0.58, -0.96] state free  (FALLBACK: primary [1.8, 1.7] was inflated)

### coordinate goals

- success: **0/5** (0.0)
- ratio: median **None**, max None, p90 None
- plan time: median 0.01 ms, p90 0.016 ms, max 0.02 ms
- map clearance: min None m, median None m, map-clearance violations 0
- TRUTH clearance: min None m, median None m, clearance violations 0, true collisions 0

| failure goal | reason | goal_state |
|---|---|---|
| [-1.03, -3.51] | goal_blocked | inflated |
| [-0.03, 3.74] | goal_outside_known | outside |
| [-1.53, 0.99] | goal_blocked | inflated |
| [2.22, 3.74] | goal_outside_known | outside |
| [0.22, -0.76] | goal_blocked | inflated |

### object goals

- success: **0/5** (0.0)
- ratio: median **None**, max None, p90 None
- plan time: median 0.0 ms, p90 0.0 ms, max 0.0 ms
- map clearance: min None m, median None m, map-clearance violations 0
- TRUTH clearance: min None m, median None m, clearance violations 0, true collisions 0

| failure goal | reason | goal_state |
|---|---|---|
| table | object_not_in_map | None |
| box | object_not_in_map | None |
| trash | object_not_in_map | None |
| plant | object_not_in_map | None |
| cabinet | object_not_in_map | None |

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | True | ok | {'id': 'obj-0007', 'kind': 'table', 'center': [0.85, -2.46]} |
| box | False | object_not_found | None |
| trash | True | ok | {'id': 'obj-0050', 'kind': 'other', 'center': [-2.02, -0.24]} |
| plant | True | ok | {'id': 'obj-0004', 'kind': 'other', 'center': [-2.19, 1.87]} |
| cabinet | True | ok | {'id': 'obj-0049', 'kind': 'other', 'center': [-2.21, 0.69]} |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 4, "removed_ids": ["obj-0012", "obj-0013", "obj-0014", "obj-0019"], "n": 5, "success": 1, "success_rate": 0.2, "ratio_median": 1.0, "truth_violations": 0, "failures": [{"goal": [-0.03, 3.74], "reason": "goal_outside_known", "goal_map": [-0.03, 3.74], "goal_state": "outside"}, {"goal": [-1.53, 0.99], "reason": "goal_blocked", "goal_map": [-1.53, 0.99], "goal_state": "inflated"}, {"goal": [2.22, 3.74], "reason": "goal_outside_known", "goal_map": [2.22, 3.74], "goal_state": "outside"}, {"goal": [0.22, -0.76], "reason": "goal_blocked", "goal_map": [0.22, -0.76], "goal_state": "inflated"}]}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [-1.03, -3.51] | False | goal_blocked | None | None |
| [-0.03, 3.74] | False | goal_outside_known | None | None |
| [-1.53, 0.99] | False | goal_blocked | None | None |
| [2.22, 3.74] | False | goal_outside_known | None | None |
| [0.22, -0.76] | False | goal_blocked | None | None |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 1/5 | 1.263 | 1.263 | 0.447 | 0 |
| 0.45 | 0/5 | None | None | None | 0 |
| 0.48 | 0/5 | None | None | None | 0 |
| 0.50 | 0/5 | None | None | None | 0 |

## drift

- grid: 6x45 @ 0.1 m; known 0, unknown 270, occupied 89, free 0
- inflation 0.45 m; wall bbox [-2.5, -2.5, -3.65, 0.3]
- start_map [3.253, 1.573] state outside

### coordinate goals

- success: **0/5** (0.0)
- ratio: median **None**, max None, p90 None
- plan time: median 0.0 ms, p90 0.006 ms, max 0.01 ms
- map clearance: min None m, median None m, map-clearance violations 0
- TRUTH clearance: min None m, median None m, clearance violations 0, true collisions 0

| failure goal | reason | goal_state |
|---|---|---|
| [-1.03, -3.51] | start_outside_known | outside |
| [-0.03, 3.74] | start_outside_known | outside |
| [-1.53, 0.99] | start_outside_known | outside |
| [2.22, 3.74] | start_outside_known | outside |
| [0.22, -0.76] | start_outside_known | outside |

### object goals

- success: **0/5** (0.0)
- ratio: median **None**, max None, p90 None
- plan time: median 0.0 ms, p90 0.0 ms, max 0.0 ms
- map clearance: min None m, median None m, map-clearance violations 0
- TRUTH clearance: min None m, median None m, clearance violations 0, true collisions 0

| failure goal | reason | goal_state |
|---|---|---|
| table | object_not_in_map | None |
| box | object_not_in_map | None |
| trash | object_not_in_map | None |
| plant | object_not_in_map | None |
| cabinet | object_not_in_map | None |

### object-goal by class (`plan_to_object(kind)`)

| kind | ok | reason | target |
|---|---|---|---|
| table | False | no_reachable_standoff | None |
| box | False | object_not_found | None |
| trash | False | no_reachable_standoff | None |
| plant | False | no_reachable_standoff | None |
| cabinet | False | no_reachable_standoff | None |

### ghost-filter sensitivity (stage-3 unmatched entries removed)

{"removed_entries": 9, "removed_ids": ["obj-0007", "obj-0008", "obj-0009", "obj-0010", "obj-0018", "obj-0023", "obj-0027", "obj-0037", "obj-0045"], "n": 5, "success": 0, "success_rate": 0.0, "ratio_median": null, "truth_violations": 0, "failures": [{"goal": [-1.03, -3.51], "reason": "start_outside_known", "goal_map": [1.51, -4.09], "goal_state": "outside"}, {"goal": [-0.03, 3.74], "reason": "start_outside_known", "goal_map": [1.06, 3.21], "goal_state": "outside"}, {"goal": [-1.53, 0.99], "reason": "start_outside_known", "goal_map": [0.13, 0.22], "goal_state": "outside"}, {"goal": [2.22, 3.74], "reason": "start_outside_known", "goal_map": [3.26, 3.66], "goal_state": "outside"}, {"goal": [0.22, -0.76], "reason": "start_outside_known", "goal_map": [2.19, -1.15], "goal_state": "outside"}]}

### resolution sensitivity (failed goals retried at 0.05 m)

| goal | ok at 0.05 m | reason | ratio | path (m) |
|---|---|---|---|---|
| [-1.03, -3.51] | False | start_outside_known | None | None |
| [-0.03, 3.74] | False | start_outside_known | None | None |
| [-1.53, 0.99] | False | start_outside_known | None | None |
| [2.22, 3.74] | False | start_outside_known | None | None |
| [0.22, -0.76] | False | start_outside_known | None | None |

### inflation sweep (coordinate goals)

| inflation (m) | success | ratio median | ratio max | map clearance | truth violations |
|---|---|---|---|---|---|
| 0.40 | 0/5 | None | None | None | 0 |
| 0.45 | 0/5 | None | None | None | 0 |
| 0.48 | 0/5 | None | None | None | 0 |
| 0.50 | 0/5 | None | None | None | 0 |

## truth-grid sensitivity (diagnosis, truth geometry as the map)

{"success": 0, "n": 5, "success_rate": 0.0, "failures": [{"goal": [-1.03, -3.51], "reason": "start_occupied", "goal_map": [-1.03, -3.51], "goal_state": "free"}, {"goal": [-0.03, 3.74], "reason": "start_occupied", "goal_map": [-0.03, 3.74], "goal_state": "free"}, {"goal": [-1.53, 0.99], "reason": "start_occupied", "goal_map": [-1.53, 0.99], "goal_state": "inflated"}, {"goal": [2.22, 3.74], "reason": "start_occupied", "goal_map": [2.22, 3.74], "goal_state": "free"}, {"goal": [0.22, -0.76], "reason": "start_occupied", "goal_map": [0.22, -0.76], "goal_state": "free"}], "note": "grid built from apps/sim truth (SimObject catalog footprint + Wall centerlines); diagnosis only, not used as a planning input"}

## failure-mode unit tests

| case | expected | got | ok |
|---|---|---|---|
| start_inside_inflation | start_blocked | start_blocked | True |
| goal_in_unknown | goal_unknown | goal_unknown | True |
| goal_inside_object | goal_occupied | goal_occupied | True |
| unreachable_goal | no_path | no_path | True |
| start_in_unknown | start_unknown | start_unknown | True |

## smoothing re-validation

{"paths_smoothed": 0, "map_clearance_violations_after_smoothing": 0, "ok": true}

