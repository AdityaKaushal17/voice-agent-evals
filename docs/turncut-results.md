# Turn-cut results — turncut-1

`AGENT_IDENTITY_MIN_DELAY=2.5`, worker in `dev` mode.

| Case | Early cut | Talk-over | Commit after line end | Seconds line end -> commit | Ceiling (s) |
|---|---|---|---|---:|---:|
| dob_pause_2s | no | no | yes | 2.763 | 4.0 |
| loan_last_four_pause | no | no | yes | 2.826 | 4.0 |
| self_correction | no | no | yes | 4.311 | 4.0 |
| post_verify_short_answer | no | no | yes | 2.843 | 4.0 |
| post_verify_short_answer | no | no | yes | 1.072 | 2.0 |
| pause_3_5s | no | no | no | - | reported |

Verdict: **FAIL**
