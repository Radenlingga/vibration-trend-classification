# vibration-trend-classification

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Radenlingga/vibration-trend-classification/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Radenlingga/vibration-trend-classification/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A dependency-free Python classifier for vibration amplitude series. For each case it reads one JSON line of `timestamps` and `values` and answers with a `label` — `sustained_rise`, `step_stable`, `spike_recovery`, `no_change` or `insufficient_data` — and, for a change, an `onset_time` estimate.

How it works, in `main.py`: a value-gap threshold separates inactive floor readings from active ones; isolated glitches are flagged against their neighbours (they still count as active timestamps for the insufficient-data rules); a sliding-window departure scan finds the first sustained move away from the local pre level; the insufficient-data rules (too few active readings, too short a span, an unconfirmed upward tail) are applied exactly as the brief states them; then the shape of what follows decides the label — recovery toward the old level is a spike, a flat new level is a step, a level that keeps climbing is a rise — and the onset is estimated from the transition shape (jump midpoint for fast moves, robust line/crossing fits for gradual rises). It passes all 8 public dev examples and runs a worst-case 30,000-point case in about 0.6 s against the 1.2 s cap.

## Run it

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
# or pipe a single case on stdin and read the answer on stdout
```

---

<sub>Entered on [make.fun](https://make.fun/?ref=5stmzyrm&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
