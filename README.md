# Receiver role and the fantasy start/sit decision

Read the ICML-format paper in `paper/Receiver_Role.pdf` or open `Receiver_Start_Sit.html` in a browser. The demo works offline. Pick a historical week and two receivers, inspect their three pregame probabilities, change any role to yes/no, and reveal the actual outcomes. “Start” means the larger probability of at least 15 full-PPR points.

## Reproduce the analysis

Tested with Python 3.12. From this folder run:

```sh
python -m pip install -r requirements.txt
python analyze.py
python build_demo.py
```

The distribution includes the full derived panel, so these scripts work offline after dependencies are installed. To regenerate the panel from public nflverse source files, run `python prepare.py` first (internet required on the first run). Raw downloads are cached under `raw/`. To use existing raw files specify `--weekly-dir` and `--pbp-dir`; the expected file names are YYYY.csv.gz and YYYY.gz, respectively. Source updates may revise historical statistics. SHA256SUMS.txt identifies the bundled derived snapshot. Rebuild the paper with `tectonic Receiver_Role.tex` in the paper directory, or import the TEX and styles into Overleaf. Results in the paper describe the bundled data snapshot.

## Data and results

- `data/receiver_games.csv.gz` contains one eligible receiver/team game per row. Keys identify season, week, team, game, and player. The four prior_* features average the preceding three completed team games in that season. Only a receiver's targets, target share, deep targets and red-zone targets enter the models. Missing recorded production is zero. No same-game feature enters the pregame forecast.
- The three observed binary concepts are high (at least eight targets), deep (at least one target with 20+ air yards), and red (at least one target from the opponent's 1–20 yard lines). The outcome is at least 15 nflverse full-PPR points. Labels follow the forecast team; no pregame injury or inactive filter is applied.
- Training uses 2017–2022, validation uses 2023, and final testing uses 2024–2025. Model structure and regularization are fixed. Validation supplies a separate chronological check.
- `results/outcome_head.csv` gives counts and smoothed success rates for the eight binary concept states. `analyze.py` multiplies independent concept probabilities to assign weights to those states. Each concept correction changes only that input to the fitted head.
- `results/metrics.csv` gives Brier score, AUC and within-week pair rankings. `concept_metrics.csv` evaluates each role forecast. `paired_brier.csv` compares the bottleneck error with each alternative via a season-week block bootstrap.
- The two prediction files contain every row evaluated in each split, its observed concepts, and forecasts for each intervention. Known_* columns are retrospective experiments. Among pairs where exactly one player clears 15, the pair metric measures whether that player was ranked higher. It is not an overall binary classification accuracy.
- `demo_template.html` and `build_demo.py` reproduce the standalone browser demo from the final test results.

## Attribution

The panel is derived from [nflverse public data releases](https://github.com/nflverse/nflverse-data/releases) under the repository's [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/). Data sources are the stats_player and pbp releases. The processing code constructs prior-game averages and role labels. The modeling approach adapts [Koh et al., Concept Bottleneck Models (ICML 2020)](https://proceedings.mlr.press/v119/koh20a.html). Official style files are from the [ICML 2024 author kit](https://icml.cc/Conferences/2024/AuthorInstructions).
