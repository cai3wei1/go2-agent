# bench_map.py 输出（自动生成，数字与 out/map_metrics.json 一致）

- generated_at: 2026-12-13 16:39:47
- command: `/home/student/go2-agent/myenv/bin/python plugins/lidar_nav/bench_map.py --dataset all`

## clean

- frames: 10
- map entries total/confirmed: 11 / 11 (tentative 1)
- truth with entry: 10/10; missed: []
- duplicate-entry rate: 0.1 (truth ids ['chair-1']); extra entries 1
- wrong-merge rate: 0.0 (entries [])
- unmatched entries: 0 (rate 0.0)
- map centre error mean/median/p90/max: 0.18 / 0.114 / 0.408 / 0.554 m
- map |L|/|W|/|H| median: 0.05 / 0.146 / 0.085 m
- map yaw |err| reliable: n=4 median=0.766 max=19.539 deg
- map class accuracy: 0.9 (9/10)
- reference single-pass: matched 9, centre median 0.103 m, |L|/|W|/|H| median 0.056 / 0.115 / 0.1 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 14, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| person | obj-0002 | other | confirmed | 10 | 0.053 | -1.1 | -0.06/+0.01/-0.17 |
| cabinet | obj-0001 | other | confirmed | 10 | 0.073 | -0.36 | -0.02/-0.10/-0.14 |
| plant | obj-0005 | other | confirmed | 9 | 0.083 | -0.23* | -0.07/-0.08/-0.10 |
| trash | obj-0003 | other | confirmed | 10 | 0.089 | -24.55* | +0.04/-0.06/-0.06 |
| chair-2 | obj-0008 | other | confirmed | 9 | 0.106 | -0.14* | +0.30/+0.21/-0.10 |
| box | obj-0004 | cube | confirmed | 10 | 0.122 | -21.97* | +0.07/-0.12/-0.05 |
| fridge | obj-0011 | other | confirmed | 8 | 0.128 | -1.8* | -0.04/-0.17/-0.12 |
| chair-1 | obj-0024 | chair | confirmed | 6 | 0.197 | 0.27* | -0.01/-0.36/-0.07 |
| sofa | obj-0006 | other | confirmed | 8 | 0.392 | 19.54 | +0.02/-0.21/-0.07 |
| table | obj-0022 | table | confirmed | 6 | 0.554 | 0.43 | -0.39/-0.63/-0.06 |

## drift

- frames: 10
- map entries total/confirmed: 10 / 10 (tentative 3)
- truth with entry: 10/10; missed: []
- duplicate-entry rate: 0.1 (truth ids ['table']); extra entries 1
- wrong-merge rate: 0.1 (entries ['obj-0017'])
- unmatched entries: 0 (rate 0.0)
- map centre error mean/median/p90/max: 0.282 / 0.207 / 0.48 / 0.568 m
- map |L|/|W|/|H| median: 0.105 / 0.176 / 0.101 m
- map yaw |err| reliable: n=4 median=10.986 max=18.334 deg
- map class accuracy: 0.7 (7/10)
- reference single-pass: matched 7, centre median 0.22 m, |L|/|W|/|H| median 0.325 / 0.261 / 0.13 m
- dynamics: removal stale latency 4 frames, removed latency 10 frames; addition confirmed latency 2 frames
- persistence: entries 15, ids match True

per-object:

| truth id | entry | pred | status | seen | c_err(m) | yaw_err(deg) | L/W/H err (m) |
|---|---|---|---|---|---|---|---|
| person | obj-0002 | other | confirmed | 10 | 0.141 | -18.33 | +0.23/+0.04/-0.15 |
| plant | obj-0006 | other | confirmed | 8 | 0.165 | 21.61* | +0.07/-0.10/-0.10 |
| cabinet | obj-0001 | other | confirmed | 10 | 0.168 | -0.97 | +0.03/-0.15/-0.19 |
| trash | obj-0035 | chair | confirmed | 3 | 0.189 | -27.46* | +0.37/+0.20/+0.12 |
| chair-1 | obj-0033 | chair | confirmed | 3 | 0.192 | -3.99* | +0.16/-0.26/-0.12 |
| box | obj-0005 | cube | confirmed | 10 | 0.222 | -25.1* | +0.14/-0.05/-0.05 |
| fridge | obj-0009 | other | confirmed | 10 | 0.297 | 8.47* | -0.07/-0.23/-0.10 |
| chair-2 | obj-0017 | table | confirmed | 5 | 0.404 | -43.05* | +0.59/+0.40/-0.10 |
| table | obj-0011 | other | confirmed | 12 | 0.471 | 4.22 | +0.06/-0.51/-0.06 |
| sofa | obj-0007 | other | confirmed | 6 | 0.568 | 17.75 | -0.03/-0.14/-0.07 |

## query performance

- entries: 1000

| query | median (us) | p90 (us) | max (us) |
|---|---|---|---|
| query_all | 52.13 | 65.97 | 409.06 |
| query_near | 62.02 | 78.98 | 328.75 |
| query_by_kind | 46.04 | 61.18 | 439.09 |
| query_at | 215.5 | 271.52 | 878.81 |
| nearest | 63.34 | 88.62 | 431.67 |

## persistence 1000-entry round-trip

{"schema": 1, "saved": "_map_roundtrip.json", "entries": 1000, "reloaded_entries": 1000, "ids_match": true, "max_center_diff_m": 0.000695}

