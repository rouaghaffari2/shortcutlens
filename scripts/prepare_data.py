"""ShortcutLens - préparation du dataset, splits et artefacts synthétiques.

Commandes :
    python scripts/prepare_data.py all
    python scripts/prepare_data.py dataset
    python scripts/prepare_data.py split
    python scripts/prepare_data.py artifacts

La simple importation de ce module ne lit ni ne modifie les données.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SIZE = 224
BOX = (24, 24, 56, 56)
COLORS = {
    "AK": "#E74C3C",
    "BCC": "#2980B9",
    "BKL": "#F1C40F",
    "DF": "#8E44AD",
    "MEL": "#1ABC9C",
    "NV": "#E67E22",
    "SCC": "#34495E",
    "VASC": "#27AE60",
}
CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC"]


def photo_path(row) -> Path:
    """Retrouve une image localement sans faire confiance à image_path absolu du CSV."""
    candidates = [
        ROOT / "Donnees" / "archive" / row.label / f"{row.image}.jpg",
        ROOT / "data" / "ISIC_2019_Training_Input" / f"{row.image}.jpg",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Image manquante : {row.image}.jpg (Donnees/archive/{row.label} ou "
        "data/ISIC_2019_Training_Input)"
    )


def create_dataset():
    """Reconstruit data/dataset.csv à partir du dépôt de données ISIC 2019."""
    root = ROOT / "Donnees" / "archive"
    labels = pd.read_csv(root / "ISIC_2019_Training_GroundTruth.csv")
    metadata = pd.read_csv(root / "ISIC_2019_Training_Metadata.csv")

    # Vérification : chaque image appartient à une seule classe
    assert labels[CLASSES].sum(axis=1).eq(1).all(), \
        "Erreur : certaines images n'appartiennent pas à une classe unique."

    # Conversion des 8 colonnes en une seule colonne "label"
    labels["label"] = labels[CLASSES].idxmax(axis=1)

    # Association image, classe et identifiant de lésion
    df = labels[["image", "label"]].merge(
        metadata[["image", "lesion_id"]],
        on="image",
        how="left",
        validate="one_to_one"
    )

    # Identifiant de groupe pour éviter les fuites entre ensembles
    missing = df["lesion_id"].isna()

    df["group_id"] = df["lesion_id"].astype("string")

    df.loc[missing, "group_id"] = (
        "image_" + df.loc[missing, "image"]
    )

    # Vérification du chemin de chaque image
    paths = []

    for row in df.itertuples():
        path = root / row.label / f"{row.image}.jpg"

        if not path.is_file():
            raise FileNotFoundError(
                f"Image introuvable : {path}"
            )

        paths.append(str(path))

    df["image_path"] = paths

    # Enregistrement du dataset
    output = ROOT / "data" / "dataset.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output, index=False)

    # Affichage des résultats
    print("\n===== DATASET ISIC 2019 =====")

    print("\nImages par classe :")
    print(df["label"].value_counts().sort_index())

    print(f"\nNombre total d'images : {len(df)}")
    print(f"Images sans identifiant de lésion : {missing.sum()}")
    print(f"Nombre de groupes : {df['group_id'].nunique()}")

    print(f"\nDataset enregistré dans : {output}")

    print("\nPréparation terminée !")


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


def prepare_image(image, label, add_artifact=False):
    """Prépare une image et ajoute éventuellement son artefact."""

    out = ImageOps.fit(
        image.convert("RGB"),
        (SIZE, SIZE),
        method=Image.Resampling.LANCZOS
    )

    if add_artifact:
        draw = ImageDraw.Draw(out)
        draw.rectangle(
            BOX,
            fill=COLORS[label],
            outline="white",
            width=2
        )

    return out


def create_artifacts():
    """Construit le manifeste (marquage déterministe) et l'aperçu des artefacts."""
    splits = pd.read_csv(ROOT / "data" / "splits.csv")

    assert set(splits["label"]) == set(COLORS)
    assert set(splits["split"]) == {"train", "val", "test"}
    assert not splits["image"].duplicated().any()

    rng = np.random.default_rng(SEED)

    # Marqueur sur 90 % des images d'entraînement
    splits["marked_train"] = False

    for label in COLORS:
        indexes = splits.index[
            (splits["split"] == "train")
            & (splits["label"] == label)
        ]

        n = round(0.90 * len(indexes))

        chosen = rng.choice(
            indexes.to_numpy(),
            size=n,
            replace=False
        )

        splits.loc[chosen, "marked_train"] = True

    # Informations nécessaires pour reproduire les artefacts
    splits["marker_color"] = splits["label"].map(COLORS)
    splits["marker_box_224"] = ",".join(map(str, BOX))

    output = ROOT / "data" / "artifact_manifest.csv"
    splits.to_csv(output, index=False)

    # Générer un aperçu avec les 8 classes
    canvas = Image.new(
        "RGB",
        (SIZE * 2, SIZE * len(COLORS)),
        "white"
    )

    draw = ImageDraw.Draw(canvas)

    for i, label in enumerate(COLORS):
        row = splits.loc[
            (splits["label"] == label)
            & (splits["split"] == "val")
        ].iloc[0]

        with Image.open(photo_path(row)) as raw:
            clean = prepare_image(raw, label, False)
            marked = prepare_image(raw, label, True)

        canvas.paste(clean, (0, i * SIZE))
        canvas.paste(marked, (SIZE, i * SIZE))

        draw.text(
            (5, i * SIZE + 5),
            f"{label} original",
            fill="white",
            stroke_width=2,
            stroke_fill="black"
        )

        draw.text(
            (SIZE + 5, i * SIZE + 5),
            f"{label} marque",
            fill="white",
            stroke_width=2,
            stroke_fill="black"
        )

    preview = ROOT / "outputs" / "previews" / "synthetic_artifacts.png"
    preview.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(preview)

    train = splits[splits["split"] == "train"]

    print("\n===== INJECTION DES ARTEFACTS =====")
    print(f"\nManifest : {output}")
    print(f"Aperçu : {preview}")

    print(
        f"\nImages d'entraînement marquées : "
        f"{train['marked_train'].sum()} / {len(train)}"
    )

    print("\nRépartition par classe :")
    print(
        train.groupby("label")["marked_train"]
        .agg(["sum", "count"])
    )

    print("\nPréparation terminée !")



def save_splits(max_per_class=1000):
    dataset_path = ROOT / "data" / "dataset.csv"
    split_path = ROOT / "data" / "splits.csv"
    df = make_splits(str(dataset_path), max_per_class or None)
    if not (df.groupby("group_id")["split"].nunique() == 1).all():
        raise AssertionError("Une lésion est répartie entre plusieurs ensembles")
    split_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(split_path, index=False)
    print(df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"\\n{len(df)} images, {df.group_id.nunique()} lésions -> {split_path}")
    print("Aucune lésion partagée entre train/val/test : OK")


def nom_run(tag="full", head="logreg", epochs=160):
    """Nom des fichiers d'un classifieur : logreg -> full, mlp -> mlp_e160_full, svm -> svm_full.
    Même règle que train_dinov2.py ; utilisé par tous les scripts et par le menu."""
    if head == "mlp":
        return f"mlp_e{epochs}_{tag}"
    if head == "svm":
        return f"svm_{tag}"
    return tag


def cosine_distance(A, B):
    """Distance cosinus ligne à ligne entre deux matrices d'embeddings."""
    numerator = np.einsum("ij,ij->i", A, B)
    denominator = np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-12)
    return 1.0 - numerator / denominator


def resolve_cache_tag(frame, root=ROOT, model_id="facebook/dinov2-small"):
    """Garde les anciens caches DINOv2 après la fusion create_artifacts.py -> prepare_data.py.

    Le nouveau tag dépend des réglages et du manifeste. Un ancien cache peut être
    réutilisé uniquement si ses image_ids concordent avec le manifeste courant.
    Cette vérification protège l'ordre des images mais ne remplace pas un contrôle
    du contenu des images en cas de modification manuelle des données.
    """
    manifest = (root / "data" / "artifact_manifest.csv").read_bytes()
    signature = json.dumps({
        "size": SIZE, "box": BOX, "colors": COLORS,
        "resize": "ImageOps.fit_LANCZOS", "marker_outline": "white_width_2",
        "marker_ratio": 0.90, "encoder_preprocessing": "nocrop_224_v1",
    }, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(signature + manifest + model_id.encode() + b"nocrop_224_v1").hexdigest()[:10]
    canonical = f"full_{digest}"
    base = root / "data" / "feature_cache"

    def matches_existing(folder):
        found = False
        for split, variant in (("train", "clean"), ("train", "biased"),
                               ("val", "clean"), ("val", "correct"), ("val", "wrong")):
            expected = frame[frame["split"] == split].reset_index(drop=True)
            for path in (folder / split / variant).glob("part_*.npz"):
                found = True
                try:
                    start = int(path.stem.split("_")[-1])
                    with np.load(path, allow_pickle=False) as block:
                        ids = block["image_ids"].astype(str).tolist()
                        emb = block["embeddings"]
                    if ids != expected["image"].iloc[start:start + len(ids)].astype(str).tolist():
                        return False
                    if emb.shape != (len(ids), 384) or not np.isfinite(emb).all():
                        return False
                except (ValueError, KeyError, OSError):
                    return False
        return found

    candidate = base / canonical
    if candidate.is_dir():
        if not matches_existing(candidate):
            raise ValueError(f"Cache canonique invalide ou vide : {candidate}")
        return canonical

    legacy = [p for p in sorted(base.glob("full_*")) if p.is_dir() and matches_existing(p)]
    if len(legacy) == 1:
        print(f"Cache existant conservé après réorganisation : {legacy[0].name}")
        return legacy[0].name
    if len(legacy) > 1:
        names = ", ".join(p.name for p in legacy)
        raise ValueError(f"Plusieurs caches complets compatibles : {names}. "
                         "Conserver le cache voulu uniquement pour éviter un mélange.")
    return canonical


def main():
    parser = argparse.ArgumentParser(description="ShortcutLens - préparation des données")
    parser.add_argument("etape", nargs="?", choices=("all", "dataset", "split", "artifacts"),
                        default="all")
    parser.add_argument("--max-per-class", type=int, default=1000,
                        help="Limite approximative par classe ; 0 pour toutes les images")
    args = parser.parse_args()
    # Sans argument, ne pas régénérer silencieusement les splits d'une étude déjà lancée.
    if len(__import__("sys").argv) == 1 and (ROOT / "data" / "artifact_manifest.csv").is_file():
        import sys
        if not sys.stdin.isatty():
            print("Manifeste déjà présent : aucune modification (mode non interactif).")
            return
        try:
            answer = input("Les données sont déjà préparées. Régénérer les splits et le manifeste ? [o/N] : ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\nAnnulé.")
            return
        if answer not in ("o", "oui", "y", "yes"):
            print("Fichiers existants conservés.")
            return
    if args.etape in ("all", "dataset"):
        create_dataset()
    if args.etape in ("all", "split"):
        save_splits(args.max_per_class)
    if args.etape in ("all", "artifacts"):
        create_artifacts()


if __name__ == "__main__":
    main()
