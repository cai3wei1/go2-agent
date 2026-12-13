# bench_map.py 输出（自动生成，数字与 out/map_metrics.json 一致）

- generated_at: 2026-12-13 18:28:14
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
- reference single-pass: matched 10, centre median 0.173 m, |L|/|W|/|H| median 0.137 / 0.184 / 0.186 m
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
- map entries total/confirmed: 14 / 14 (tentative 3)
- truth with entry: 10/10; missed: []
- duplicate-entry rate: 0.0 (truth ids []); extra entries 0
- wrong-merge rate: 0.0 (entries [])
- unmatched entries: 5 (rate 0.357)
- map centre error mean/median/p90/max: 0.265 / 0.182 / 0.51 / 0.554 m
- map |L|/|W|/|H| median: 0.124 / 0.172 / 0.128 m
- map yaw |err| reliable: n=4 median=8.871 max=12.425 deg
- map class accuracy: 0.7 (7/10)
- reference single-pass: matched 10, centre median 0.177 m, |L|/|W|/|H| median 0.157 / 0.254 / 0.121 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 24, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| trash | obj-0002 | other | confirmed | 10 | 0.095 | -40.51* | +0.11/-0.06/-0.06 |
| plant | obj-0008 | chair | confirmed | 9 | 0.11 | 27.27* | +0.02/-0.15/-0.21 |
| chair-1 | obj-0044 | chair | confirmed | 3 | 0.153 | 0.93* | +0.12/-0.36/-0.08 |
| cabinet | obj-0003 | other | confirmed | 8 | 0.155 | 10.84 | +0.01/-0.08/-0.85 |
| chair-2 | obj-0024 | table | confirmed | 6 | 0.161 | 14.47* | +0.83/+0.47/-0.16 |
| box | obj-0013 | cube | confirmed | 8 | 0.204 | 38.07* | +0.12/-0.12/-0.05 |
| fridge | obj-0004 | other | confirmed | 8 | 0.214 | -21.05* | +0.01/-0.19/-0.75 |
| person | obj-0009 | other | confirmed | 12 | 0.498 | -12.42 | +0.21/-0.04/-0.43 |
| sofa | obj-0007 | other | confirmed | 9 | 0.505 | -1.59 | +0.43/-0.57/-0.07 |
| table | obj-0025 | other | confirmed | 6 | 0.554 | -6.9 | -0.37/-0.54/-0.10 |

## query performance

- entries: 1000

| query | median (us) | p90 (us) | max (us) |
|---|---|---|---|
| query_all | 50.11 | 60.41 | 305.26 |
| query_near | 61.07 | 71.96 | 445.79 |
| query_by_kind | 46.31 | 58.42 | 389.94 |
| query_at | 203.89 | 218.4 | 672.21 |
| nearest | 60.77 | 74.33 | 372.14 |

## persistence 1000-entry round-trip

{"schema": 1, "saved": "_map_roundtrip.json", "entries": 1000, "reloaded_entries": 1000, "ids_match": true, "max_center_diff_m": 0.000695}

