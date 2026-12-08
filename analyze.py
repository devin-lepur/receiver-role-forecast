"""Fit models, evaluate the temporal splits and perform concept interventions."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"results"
FEATURES = ["prior_targets", "prior_target_share", "prior_deep", "prior_red"]
CONCEPTS = ["high", "deep", "red"]
STATES = np.array(list(product([0, 1], repeat=3)))


def fit_binary(x, y):
    return make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=500)).fit(x, y)


def marginalize(probs, rates):
    # Eight mutually exclusive concept combinations; independence approximation.
    weights = np.where(STATES[None,:,:], probs[:,None,:], 1-probs[:,None,:]).prod(axis=2)
    return weights @ rates


def pairs(frame, prediction):
    hits = total = 0
    for _, group in frame.groupby(["season", "week"]):
        yes = group.loc[group.hit, prediction].to_numpy()
        no = group.loc[~group.hit, prediction].to_numpy()
        difference = yes[:,None] - no[None,:]
        hits += (difference > 0).sum() + .5*(difference == 0).sum()
        total += difference.size
    return total, hits / total


def main():
    OUT.mkdir(exist_ok=True)
    panel = pd.read_csv(ROOT/"data/receiver_games.csv.gz")
    panel["hit"] = panel.ppr.ge(15)
    train = panel.loc[panel.season <= 2022]
    models = [fit_binary(train[FEATURES], train[c]) for c in CONCEPTS]
    direct = fit_binary(train[FEATURES], train.hit)
    base = train.hit.mean()
    cells = []
    for state in STATES:
        group = train[(train[CONCEPTS] == state).all(axis=1)]
        cells.append([*map(int,state), len(group), int(group.hit.sum()),
                      (group.hit.sum()+10*base)/(len(group)+10)])
    cells = pd.DataFrame(cells, columns=[*CONCEPTS,"n","hits","rate"])
    cells.to_csv(OUT/"outcome_head.csv", index=False)
    rates = cells.rate.to_numpy()
    scores, role_scores = [], []
    for split, frame in [("validation",panel[panel.season.eq(2023)].copy()),
                         ("test",panel[panel.season.ge(2024)].copy())]:
        probs = np.column_stack([m.predict_proba(frame[FEATURES])[:,1] for m in models])
        frame["bottleneck"] = marginalize(probs, rates)
        frame["direct"] = direct.predict_proba(frame[FEATURES])[:,1]
        frame["base"] = base
        frame["known_all"] = marginalize(frame[CONCEPTS].to_numpy(), rates)
        for i,c in enumerate(CONCEPTS):
            frame["prob_"+c] = probs[:,i]
            edited = probs.copy()
            edited[:,i] = frame[c]
            frame["known_"+c] = marginalize(edited, rates)
            role_scores.append(dict(split=split,concept=c,auc=roc_auc_score(frame[c],probs[:,i]),
                brier=brier_score_loss(frame[c], probs[:,i]),frequency=frame[c].mean()))
        for name in ["base","direct","bottleneck","known_high","known_deep","known_red","known_all"]:
            count, accuracy = pairs(frame, name)
            scores.append(dict(split=split, model=name, n=len(frame), successes=frame.hit.sum(),
                brier=brier_score_loss(frame.hit, frame[name]), auc=roc_auc_score(frame.hit,frame[name]),
                discordant_pairs=count, pair_accuracy=accuracy))
        frame.to_csv(OUT/(split+"_predictions.csv.gz"), index=False)
    # Paired bootstrap by season-week for test Brier differences (same rows for both models).
    rng = np.random.default_rng(2026)
    y = frame.hit.to_numpy().astype(float)
    comparisons = {}
    for name in ["direct", "known_high", "known_deep", "known_red","known_all"]:
        diff = (frame.bottleneck-y)**2 - (frame[name]-y)**2
        blocks = diff.groupby([frame.season,frame.week]).agg(["sum","count"]).to_numpy()
        idx = rng.integers(len(blocks), size=(5000,len(blocks)))
        sums, ns = blocks[idx].sum(axis=1).T
        comparisons[name] = [diff.mean(),*np.quantile(sums/ns,[.025,.975])]
    pd.DataFrame.from_dict(comparisons,orient="index",columns=["difference","lower","upper"]).to_csv(
        OUT/"paired_brier.csv",index_label="comparison")
    pd.DataFrame(scores).to_csv(OUT/"metrics.csv", index=False)
    pd.DataFrame(role_scores).to_csv(OUT/"concept_metrics.csv", index=False)
    print(pd.DataFrame(scores).to_string(index=False))


if __name__ == "__main__":
    main()
