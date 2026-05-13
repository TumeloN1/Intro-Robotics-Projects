# Results

Selected lightweight progress logs from Ant-v4 behavior cloning runs.

| File | Eval average return | Expert/demo return | Training loss |
| --- | ---: | ---: | ---: |
| `bc_ant_baseline_progress.csv` | `2561.0417` | `4713.6533` | `0.0016883` |
| `bc_ant_tuned_progress.csv` | `4687.5283` | `4713.6533` | `0.0003092` |

The tuned run reached approximately `99%` of the expert demonstration return on the logged evaluation rollout. The resume-safe summary is `4.6k+` Ant-v4 return against a `4.71k` expert return.
