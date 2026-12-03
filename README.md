# makefun-vibration-trend

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xsrazy/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/xsrazy/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A program that reads an irregularly sampled vibration series, identifies its underlying trend, and estimates the start of any lasting or temporary change.

It classifies each series as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data`, and reports the onset time of a change when there is one.

## How it works

All analysis runs in log10 amplitude, in a single Python file with no dependencies:

1. **Floor split** — inactive periods log a low floor level; the largest gap in the sorted log-values separates floor readings from active ones (with a re-split when the low side is itself bimodal, e.g. a step hiding below the floor).
2. **Insufficient-data rules** — fewer than 15 active readings, or an active span under 14 days, means `insufficient_data`; a clear upward departure only at the very end, with 2–5 elevated readings, is rule C.
3. **Time-window bins** — active readings are binned into ~7-day windows (median time, median log value), which averages out daily and weekly cycles and resists isolated sensor glitches.
4. **Model fits** — a step (two constant levels), a rise (hinge: constant then a line), and a spike (constant, elevated, constant) are fitted to the bins by weighted least squares. Each model must beat the null fit and pass shape checks: a step must be abrupt (few bins in the transition band, flat plateau), a spike must peak significantly above both surrounding levels and recover, and a rise must keep climbing.
5. **Onset refinement** — a step's onset comes from a two-sample t-scan around the bin split followed by a threshold crossing anchored at the scan result; a rise's onset is the kink of a broken-stick fit on the raw readings near the hinge point; a spike's onset is the midpoint between the last baseline reading and the first sustained elevated reading.
6. **Confirmation** — a detected change needs at least 6 readings strictly before the onset spanning 10 days, and at least 7 at or after it spanning 14 days; otherwise it is `insufficient_data` at the very end, or `no_change` early on.

## Run it

```sh
python3 main.py
```

It reads every `.in` file from `MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching `.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`). Each output is one JSON line with exactly two keys:

```json
{"label": "step_stable", "onset_time": 74.088}
```

Output files are written with mode 0644 and the program is deterministic: two runs on the same input produce byte-identical output.

## Tests

- All 8 public dev examples pass against the kit's own checker.
- A synthetic suite in `tests/` (`python3 tests/gen_synth.py`) covers linear, exponential, two-stage and decelerating rises; abrupt, small, ramped and overshooting steps and steps across long gaps; wide, narrow, partial and large spikes; flat series, drifts, transients, glitches and cycles; and the insufficient-data rules A, B and C: 27/27 pass.
- A 30,000-reading series classifies in ~0.4 s, well under the 1.2 s per-case cap.

---

<sub>Entered on [make.fun](https://make.fun/?ref=vt8phga2&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
