"""
Dataset analytics + machine-learning model trained on data/wsn_dataset.csv

Task: given a sensor's state at one snapshot, predict whether it will be
DEAD by the next snapshot (100 rounds later). The model's feature importances
show which node properties matter most for cluster-head selection.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

FEATURES = ["residual_energy_J", "neighbor_density", "dist_to_bs_m",
            "ch_history_load", "x_m", "y_m"]


def load(csv="data/wsn_dataset.csv"):
    return pd.read_csv(csv)


def summary(df):
    g = df.groupby("round")
    snap = g.agg(alive=("alive", "sum"),
                 energy=("residual_energy_J", "sum"),
                 heads=("is_cluster_head", "sum"),
                 packets=("packets_sent", "sum")).reset_index()
    snap["energy_pct"] = (snap["energy"] / (df["node_id"].nunique() * 0.5) * 100).round(2)
    return {
        "nodes": int(df["node_id"].nunique()),
        "rows": int(len(df)),
        "snapshots": snap.to_dict("records"),
        "columns": list(df.columns),
        "lifetime_rounds": int(df.loc[df.alive == 1, "round"].max()),
    }


def train(df):
    """Pair each snapshot with the next one and learn who dies in between."""
    rounds = sorted(df["round"].unique())
    parts = []
    for a, b in zip(rounds[:-1], rounds[1:]):
        cur = df[(df["round"] == a) & (df.alive == 1)]
        nxt = df[df["round"] == b].set_index("node_id")["alive"]
        cur = cur.assign(dies=(1 - cur["node_id"].map(nxt)).values)
        parts.append(cur)
    data = pd.concat(parts)
    X, y = data[FEATURES], data["dies"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=7, stratify=y)
    model = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=7, n_jobs=-1)
    model.fit(Xtr, ytr)
    proba = model.predict_proba(Xte)[:, 1]
    return {
        "samples": int(len(data)),
        "accuracy": round(float(accuracy_score(yte, proba > .5)) * 100, 1),
        "auc": round(float(roc_auc_score(yte, proba)), 3),
        "importance": sorted(
            [{"feature": f, "value": round(float(v) * 100, 1)}
             for f, v in zip(FEATURES, model.feature_importances_)],
            key=lambda r: -r["value"]),
    }


if __name__ == "__main__":
    d = load()
    print(summary(d)["lifetime_rounds"], "rounds recorded")
    print(train(d))
