"""Découpage train / val / test commun à tout le projet ShortcutLens.

- Lit data/dataset.csv (colonnes image, label, group_id, image_path, ...).
- Toutes les images d'une même lésion (même group_id) vont dans le MÊME
  ensemble : sinon le modèle « reconnaît » au test une lésion vue à
  l'entraînement et les scores sont gonflés.
- Stratifié par classe, graine fixe : résultat identique sur toutes les machines.

Usage (depuis la racine du projet) :
    python common/split.py --dataset data/dataset.csv --out data/splits.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def make_splits(dataset_csv: str, max_per_class: int | None = None) -> pd.DataFrame:
    df = pd.read_csv(dataset_csv).sort_values("image").reset_index(drop=True)

    # Sous-ensemble adapté au calcul : on tire des LÉSIONS (groupes) entières
    # par classe jusqu'à atteindre environ max_per_class images.
    if max_per_class:
        rng = np.random.default_rng(SEED)
        keep = []
        for c in CLASSES:
            sizes = df[df["label"] == c].groupby("group_id").size()
            groups = rng.permutation(sizes.index.to_numpy())  # copie mélangée
            cum = sizes.loc[groups].cumsum()
            keep += list(groups[: max(1, (cum <= max_per_class).sum())])
        df = df[df["group_id"].isin(keep)].reset_index(drop=True)

    # 7 plis : 1 pour le test, 1 pour la validation, 5 pour l'entraînement
    # (~71 % / 14,5 % / 14,5 %), sans jamais couper une lésion.
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=SEED)
    fold = np.empty(len(df), int)
    for k, (_, idx) in enumerate(sgkf.split(df, df["label"], df["group_id"])):
        fold[idx] = k
    df["split"] = np.select([fold == 0, fold == 1], ["test", "val"], "train")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="data/dataset.csv")
    p.add_argument("--out", default="data/splits.csv")
    p.add_argument("--max-per-class", type=int, default=1000,
                   help="0 = toutes les images")
    a = p.parse_args()
    s = make_splits(a.dataset, a.max_per_class or None)

    # Vérification : aucune lésion partagée entre deux ensembles
    assert (s.groupby("group_id")["split"].nunique() == 1).all()
    s.to_csv(a.out, index=False)
    print(s.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\n{len(s)} images, {s.group_id.nunique()} lésions -> {a.out}")
    print("Aucune lésion partagée entre train/val/test : OK")
