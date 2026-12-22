# Release test runs (measured 2026-12-21)

Built from the saved run files only. No secrets or project references. A value the run did not
capture is marked `not recorded`; the silence between the two date-of-birth parts was not
recorded.

| Run | Setting (s) | Line length (s) | Commit from line start (s) | Talk-over |
|---|---:|---:|---:|---|
| arm1 | 2.5 | 8.81 | 6.47 | no |
| arm2 | 1.5 | 8.79 | 6.64 | no |
| arm3 | 2.5 | 8.76 | 5.98 | no |
| arm4 | 1.5 | 8.36 | 5.58 | no |
| arm5 | 2.5 | 8.80 | 6.37 | yes |
| arm6 | 1.5 | 8.52 | 6.15 | yes |
| arm7 | 2.5 | 8.34 | 6.04 | yes |
| arm8 | 1.5 | 8.85 | 6.12 | yes |
| arm9 | 2.5 | 8.82 | 6.01 | no |
| arm10 | 1.5 | 8.50 | 5.86 | no |

## Diagnostic log — one scripted call per detector mode (2026-12-22)

Same scripted line (a 2 s pause inside the date of birth), `AGENT_MAX_ENDPOINTING_DELAY=2.5`.
These are what the worker debug log recorded; the log does not record why the detector was
confident.

| Mode | Detector | Probability | unlikely_threshold | endpointing_delay (s) | commit from line start (s) |
|---|---|---|---:|---:|---:|
| `start` (local) | turn-detector-v1-mini | 0.86 / 0.96 | 0.25 | 0.30 | 6.73 |
| `dev` (cloud) | turn-detector-v1 | 0.98 / 0.99 | 0.36 | 0.30 | 6.23 |

Scripted part and line timestamps are when the simulator handed audio to the sender (up to
~1 s before playout), not when the caller's last frame reached the worker. Both commits fall
inside the scripted pause, and the applied `endpointing_delay` is the 0.30 s minimum in both
modes.
