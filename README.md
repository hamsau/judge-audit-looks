# Check your LLM-judge audit once, or twenty times?

Code and results for the blog post of the same name. Everything is a simulation: no model calls, no API keys, no external data.

## What is here

| Path | What it does | Post section |
| --- | --- | --- |
| `src/reproduce_xu_sim.py` | Reimplements the Section 4.1 simulation of Xu, Karampatziakis and Mineiro (NeurIPS 2024, arXiv 2406.10490) and reports the logged and the certified final bound | Notes from reproducing the anchor paper |
| `src/judge_audit.py` | Judge audit: Clopper-Pearson checked once or 20 times vs the certified Xu et al. betting bound; rare-failure slice | What 20 looks do; Agreement hides rare failures |
| `src/alt_bounds.py` | Same label streams: Bonferroni, exact Pocock and O'Brien-Fleming group sequential designs, Xu et al. with and without the bet-size sign quirk, Waudby-Smith and Ramdas | The price list; Is the price anytime validity or the bet size? |
| `src/make_figures.py` | Figures 1 and 2 from the stored results | Figures 1 and 2 |
| `results/` | Stored outputs used in the post | |
| `figures/` | Figures 1 and 2 | |

## Setup

Python 3.10 or later.

```
pip install -r requirements.txt
```

## Reproduce

```
bash run_all.sh
```

This rewrites everything in `results/` and `figures/`. It takes about 10 minutes on a 2-core machine, most of it in the 600-seed reproduction. Fresh runs match the stored results exactly; figures can differ slightly in font rendering across matplotlib versions. Each step can also be run on its own:

```
python3 src/reproduce_xu_sim.py --trials 100 --seed0 1   --json results/xu_seeds1-100.json
python3 src/reproduce_xu_sim.py --trials 500 --seed0 101 --json results/xu_seeds101-600.json
python3 src/judge_audit.py --trials 5000 --check --part overall
python3 src/judge_audit.py --trials 5000 --part slice
python3 src/alt_bounds.py --errors 0.04,0.06,0.08,0.09
python3 src/alt_bounds.py --errors 0.10,0.11,0.12
python3 src/make_figures.py
```

`judge_audit.py` and `alt_bounds.py` merge partial runs into one JSON, so the two calls of each can run separately. `--check` confirms that the vectorized betting engine in `judge_audit.py` gives the same certified bound as the scalar reimplementation in `reproduce_xu_sim.py`, on 20 seeds of Xu et al.'s own setting.

All randomness comes from `numpy.random.default_rng` with fixed seeds: 20261125 for the overall audit, 20261126 for the rare-failure slice, and seeds 1 to 600 for the reproduction. Every method in `judge_audit.py` and `alt_bounds.py` sees the same label streams.

## Settings

Bar 0.10, confidence 95% (alpha 0.05), at most 1,000 labels, 20 looks every 50 labels, 5,000 simulated audits per true error rate. The betting bound uses a 101-point grid of candidate error levels and the Eq. (4) certified value from Xu et al. The rare-failure slice has 5% true failures, a 3% false-fail rate on passing outputs, and a miss-rate bar of 0.20.

## Notes

- The Xu et al. reimplementation was written from a reading of the authors' public code (github.com/neilzxu/active-rcps, commit a67f85d). Their code is not included or executed here.
- Published values in the reproduction comparison were read off the figures in the authors' repository by pixel position (about 0.001 precision).

## License

MIT. See `LICENSE`.
