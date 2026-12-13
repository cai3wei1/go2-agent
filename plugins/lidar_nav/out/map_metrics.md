# bench_map.py 输出（自动生成，数字与 out/map_metrics.json 一致）

- generated_at: 2026-12-13 16:03:14
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_map.py --dataset all`

## clean

- frames: 10
- map entries total/confirmed: 10 / 10 (tentative 0)
- truth with entry: 10/10; missed: []
- duplicate-entry rate: 0.0 (truth ids []); extra entries 0
- wrong-merge rate: 0.0 (entries [])
- unmatched entries: 0 (rate 0.0)
- map centre error mean/median/p90/max: 0.162 / 0.123 / 0.29 / 0.344 m
- map |L|/|W|/|H| median: 0.065 / 0.127 / 0.13 m
- map yaw |err| reliable: n=4 median=3.173 max=13.574 deg
- map class accuracy: 1.0 (10/10)
- reference single-pass: matched 10, centre median 0.119 m, |L|/|W|/|H| median 0.069 / 0.124 / 0.125 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 11, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| chair-2 | obj-0012 | chair | confirmed | 7 | 0.028 | -0.27* | +0.04/-0.01/-0.11 |
| person | obj-0003 | other | confirmed | 10 | 0.051 | -2.75 | -0.06/+0.01/-0.23 |
| cabinet | obj-0001 | other | confirmed | 10 | 0.081 | -0.43 | -0.02/-0.11/-0.19 |
| plant | obj-0005 | other | confirmed | 9 | 0.111 | -0.14* | -0.10/-0.11/-0.11 |
| trash | obj-0008 | other | confirmed | 8 | 0.117 | -44.48* | +0.07/-0.04/-0.16 |
| box | obj-0009 | cube | confirmed | 8 | 0.128 | 43.34* | +0.12/-0.14/-0.10 |
| chair-1 | obj-0022 | chair | confirmed | 3 | 0.197 | -0.08* | +0.02/-0.36/-0.09 |
| fridge | obj-0002 | other | confirmed | 10 | 0.275 | -38.11* | +0.09/-0.29/-0.15 |
| sofa | obj-0014 | other | confirmed | 6 | 0.284 | 13.57 | +0.03/-0.16/-0.22 |
| table | obj-0011 | table | confirmed | 14 | 0.344 | 3.6 | -0.39/-0.63/-0.11 |

## drift

- frames: 10
- map entries total/confirmed: 12 / 12 (tentative 6)
- truth with entry: 9/10; missed: ['chair-1']
- duplicate-entry rate: 0.0 (truth ids []); extra entries 0
- wrong-merge rate: 0.0 (entries [])
- unmatched entries: 4 (rate 0.333)
- map centre error mean/median/p90/max: 0.3 / 0.234 / 0.613 / 0.647 m
- map |L|/|W|/|H| median: 0.191 / 0.144 / 0.16 m
- map yaw |err| reliable: n=4 median=7.192 max=19.197 deg
- map class accuracy: 0.556 (5/9)
- reference single-pass: matched 8, centre median 0.339 m, |L|/|W|/|H| median 0.204 / 0.33 / 0.13 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 25, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| person | obj-0003 | other | confirmed | 10 | 0.107 | -19.2 | +0.15/+0.06/-0.27 |
| plant | obj-0005 | chair | confirmed | 7 | 0.118 | -6.44* | -0.04/-0.14/-0.16 |
| cabinet | obj-0001 | other | confirmed | 7 | 0.157 | -3.14 | +0.21/-0.09/-0.23 |
| trash | obj-0011 | other | confirmed | 8 | 0.18 | -25.91* | +0.31/+0.19/-0.16 |
| box | obj-0012 | other | confirmed | 8 | 0.234 | -42.12* | +0.20/-0.11/-0.10 |
| fridge | obj-0002 | other | confirmed | 9 | 0.305 | -4.9* | +0.04/-0.14/-0.10 |
| chair-2 | obj-0014 | other | confirmed | 7 | 0.348 | 5.75* | +0.46/+0.21/-0.06 |
| table | obj-0035 | other | confirmed | 3 | 0.604 | 1.4 | -0.19/-0.57/-0.08 |
| sofa | obj-0033 | other | confirmed | 2 | 0.647 | -11.24 | +0.02/-0.56/-0.22 |

## query performance

- entries: 1000

| query | median (us) | p90 (us) | max (us) |
|---|---|---|---|
| query_all | 51.79 | 57.03 | 280.61 |
| query_near | 65.22 | 94.64 | 422.13 |
| query_by_kind | 46.28 | 72.71 | 208.78 |
| query_at | 216.7 | 240.89 | 929.18 |
| nearest | 71.23 | 89.3 | 394.93 |

## persistence 1000-entry round-trip

{"schema": 1, "saved": "_map_roundtrip.json", "entries": 1000, "reloaded_entries": 1000, "ids_match": true, "max_center_diff_m": 0.000695}

