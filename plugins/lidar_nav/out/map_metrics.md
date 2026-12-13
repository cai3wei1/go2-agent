# bench_map.py 输出（自动生成，数字与 out/map_metrics.json 一致）

- generated_at: 2026-12-13 16:57:40
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_map.py --dataset all`

## clean

- frames: 10
- map entries total/confirmed: 13 / 13 (tentative 1)
- truth with entry: 8/10; missed: ['cabinet', 'fridge']
- duplicate-entry rate: 0.286 (truth ids ['table', 'chair-2']); extra entries 3
- wrong-merge rate: 0.077 (entries ['obj-0028'])
- unmatched entries: 4 (rate 0.308)
- map centre error mean/median/p90/max: 0.298 / 0.178 / 0.593 / 0.658 m
- map |L|/|W|/|H| median: 0.194 / 0.126 / 0.139 m
- map yaw |err| reliable: n=3 median=1.002 max=11.632 deg
- map class accuracy: 1.0 (8/8)
- reference single-pass: matched 8, centre median 0.179 m, |L|/|W|/|H| median 0.175 / 0.121 / 0.146 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 23, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| person | obj-0010 | other | confirmed | 9 | 0.007 | -1.0 | -0.26/-0.04/-0.47 |
| chair-2 | obj-0019 | chair | confirmed | 7 | 0.116 | -10.44* | +0.30/+0.01/-0.20 |
| trash | obj-0003 | other | confirmed | 10 | 0.119 | -41.56* | +0.07/-0.11/-0.06 |
| box | obj-0017 | cube | confirmed | 8 | 0.158 | 42.31* | +0.10/-0.14/-0.05 |
| chair-1 | obj-0041 | chair | confirmed | 2 | 0.197 | -0.07* | -0.01/-0.36/-0.17 |
| table | obj-0033 | table | confirmed | 5 | 0.562 | 0.45 | -0.39/-0.65/-0.07 |
| sofa | obj-0008 | other | confirmed | 10 | 0.565 | 11.63 | -0.13/-0.49/-0.11 |
| plant | obj-0023 | other | confirmed | 6 | 0.658 | 1.12* | +1.45/+0.08/+0.37 |

## drift

- frames: 10
- map entries total/confirmed: 19 / 19 (tentative 7)
- truth with entry: 4/10; missed: ['sofa', 'table', 'chair-1', 'fridge', 'box', 'plant']
- duplicate-entry rate: 0.0 (truth ids []); extra entries 0
- wrong-merge rate: 0.0 (entries [])
- unmatched entries: 13 (rate 0.684)
- map centre error mean/median/p90/max: 0.138 / 0.158 / 0.178 / 0.184 m
- map |L|/|W|/|H| median: 0.144 / 0.117 / 0.32 m
- map yaw |err| reliable: n=2 median=17.333 max=27.169 deg
- map class accuracy: 0.75 (3/4)
- reference single-pass: matched 6, centre median 0.452 m, |L|/|W|/|H| median 0.378 / 0.154 / 0.61 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 38, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| trash | obj-0004 | other | confirmed | 10 | 0.051 | 2.9* | +0.16/+0.07/-0.06 |
| cabinet | obj-0002 | table | confirmed | 3 | 0.152 | -7.5 | +0.09/-0.18/-0.97 |
| person | obj-0015 | other | confirmed | 9 | 0.165 | -27.17 | +0.12/-0.01/-0.45 |
| chair-2 | obj-0025 | chair | confirmed | 5 | 0.184 | 8.54* | +0.23/+0.16/-0.19 |

## query performance

- entries: 1000

| query | median (us) | p90 (us) | max (us) |
|---|---|---|---|
| query_all | 52.0 | 56.8 | 417.03 |
| query_near | 62.91 | 75.32 | 399.01 |
| query_by_kind | 46.29 | 52.4 | 276.27 |
| query_at | 212.34 | 237.27 | 983.23 |
| nearest | 64.52 | 76.79 | 1035.03 |

## persistence 1000-entry round-trip

{"schema": 1, "saved": "_map_roundtrip.json", "entries": 1000, "reloaded_entries": 1000, "ids_match": true, "max_center_diff_m": 0.000695}

