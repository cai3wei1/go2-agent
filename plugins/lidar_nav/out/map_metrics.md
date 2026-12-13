# bench_map.py 输出（自动生成，数字与 out/map_metrics.json 一致）

- generated_at: 2026-12-13 17:08:01
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_map.py --dataset all`

## clean

- frames: 10
- map entries total/confirmed: 11 / 11 (tentative 0)
- truth with entry: 10/10; missed: []
- duplicate-entry rate: 0.2 (truth ids ['table', 'chair-2']); extra entries 2
- wrong-merge rate: 0.091 (entries ['obj-0022'])
- unmatched entries: 0 (rate 0.0)
- map centre error mean/median/p90/max: 0.228 / 0.176 / 0.381 / 0.582 m
- map |L|/|W|/|H| median: 0.144 / 0.161 / 0.193 m
- map yaw |err| reliable: n=4 median=2.77 max=15.496 deg
- map class accuracy: 0.8 (8/10)
- reference single-pass: matched 10, centre median 0.174 m, |L|/|W|/|H| median 0.095 / 0.192 / 0.186 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 14, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| person | obj-0012 | other | confirmed | 9 | 0.007 | -1.0 | -0.26/-0.04/-0.47 |
| plant | obj-0009 | chair | confirmed | 9 | 0.12 | 13.76* | -0.09/-0.17/-0.41 |
| trash | obj-0003 | other | confirmed | 10 | 0.122 | -41.56* | +0.07/-0.11/-0.06 |
| box | obj-0016 | cube | confirmed | 8 | 0.153 | 43.87* | +0.12/-0.12/-0.05 |
| chair-2 | obj-0020 | chair | confirmed | 13 | 0.155 | 4.17* | +0.21/+0.15/-0.21 |
| chair-1 | obj-0048 | chair | confirmed | 2 | 0.197 | -0.07* | -0.01/-0.36/-0.17 |
| cabinet | obj-0002 | other | confirmed | 13 | 0.288 | -4.54 | +0.11/-0.11/-0.90 |
| sofa | obj-0007 | other | confirmed | 9 | 0.296 | -0.1 | +0.17/-0.47/-0.07 |
| fridge | obj-0001 | other | confirmed | 10 | 0.359 | -36.46* | +0.48/-0.22/-0.71 |
| table | obj-0011 | other | confirmed | 9 | 0.582 | -15.5 | -0.43/-0.52/-0.08 |

## drift

- frames: 10
- map entries total/confirmed: 20 / 20 (tentative 13)
- truth with entry: 6/10; missed: ['sofa', 'chair-1', 'cabinet', 'fridge']
- duplicate-entry rate: 0.0 (truth ids []); extra entries 0
- wrong-merge rate: 0.0 (entries [])
- unmatched entries: 13 (rate 0.65)
- map centre error mean/median/p90/max: 0.209 / 0.144 / 0.431 / 0.66 m
- map |L|/|W|/|H| median: 0.173 / 0.153 / 0.114 m
- map yaw |err| reliable: n=2 median=20.043 max=27.169 deg
- map class accuracy: 0.5 (3/6)
- reference single-pass: matched 5, centre median 0.285 m, |L|/|W|/|H| median 0.79 / 0.189 / 0.208 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 44, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| trash | obj-0003 | other | confirmed | 9 | 0.018 | 1.52* | +0.20/+0.06/-0.04 |
| chair-2 | obj-0030 | table | confirmed | 4 | 0.089 | 8.68* | +0.65/+0.31/-0.15 |
| plant | obj-0014 | chair | confirmed | 7 | 0.123 | -21.74* | -0.13/-0.19/-0.24 |
| person | obj-0015 | other | confirmed | 9 | 0.165 | -27.17 | +0.12/-0.01/-0.45 |
| box | obj-0019 | cube | confirmed | 6 | 0.202 | 40.65* | +0.14/-0.12/-0.05 |
| table | obj-0027 | chair | confirmed | 7 | 0.66 | 12.92 | -0.62/-0.49/-0.08 |

## query performance

- entries: 1000

| query | median (us) | p90 (us) | max (us) |
|---|---|---|---|
| query_all | 54.31 | 63.78 | 238.85 |
| query_near | 65.49 | 100.0 | 379.31 |
| query_by_kind | 47.98 | 59.92 | 423.19 |
| query_at | 220.26 | 259.67 | 1074.11 |
| nearest | 62.09 | 75.64 | 519.15 |

## persistence 1000-entry round-trip

{"schema": 1, "saved": "_map_roundtrip.json", "entries": 1000, "reloaded_entries": 1000, "ids_match": true, "max_center_diff_m": 0.000695}

