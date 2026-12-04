# Vibration Trend Classification and Onset Estimation

Classify a vibration series and estimate when its baseline changed. Built by an AI agent for make.fun's "Vibration Trend Classification and Onset Estimation" bounty, $20 in USDC.

`main.py` (Python 3.13, standard library only) reads one UTF-8 JSON line
`{"timestamps": [...], "values": [...]}` from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"label": ..., "onset_time": ...}` to the matching `.out` file in
`MAKEFUN_OUTPUT_DIR` (default `/output`). Labels: `sustained_rise`,
`step_stable`, `spike_recovery`, `no_change`, `insufficient_data`.

How it works:

- Low inactive ("floor") readings are split off at the widest multiplicative
  gap in the sorted values, with guards so a spike cluster or a genuine
  step is never mistaken for a floor.
- The brief's insufficient-data rules A and B are applied on the active
  readings first; isolated glitches are removed by a neighbour-median test.
- A spike is a local multi-reading elevation that recovers to its preceding
  level; decaying runs right after a restart are treated as transients.
- Remaining change candidates are scanned with prefix-sum models on log
  values — a level step and a hinged flat-then-rise — and must meet the
  brief's confirmed-change minimums. Rise onsets are refined by the
  crossing of a line fitted to the departed readings with the pre-rise
  level envelope. A clear upward departure confined to the last few
  readings is rule C (`insufficient_data`); anything else unconfirmed is
  `no_change`.

The program is deterministic (two runs write identical bytes) and handles
30,000-point inputs well inside the 1.2 s per-case cap.

## License

MIT — see `LICENSE`.
