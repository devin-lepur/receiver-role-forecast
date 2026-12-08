"""Embed historical forecasts and the fitted outcome table in an offline demo."""
import json
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
frame = pd.read_csv(root/"results/test_predictions.csv.gz")
weeks = {}
for (year, week), g in frame.groupby(["season","week"]):
    weeks[f"{year} · Week {week}"] = [
        [f"{r.player} ({r.team})", r.prob_high, r.prob_deep, r.prob_red,
         r.high, r.deep, r.red, r.ppr] for r in g.sort_values("player").itertuples()]
rates = pd.read_csv(root/"results/outcome_head.csv").rate.tolist()
html = (root/"demo_template.html").read_text()
(root/"Receiver_Start_Sit.html").write_text(html.replace("/*DATA*/",json.dumps(weeks).replace("<","\\u003c"))
                                          .replace("/*RATES*/",json.dumps(rates)))
