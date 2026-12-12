from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

from paths import photo_path

ROOT = Path(__file__).resolve().parents[1]

SEED = 42
SIZE = 224
BOX = (24, 24, 56, 56)

# Chaque classe possède son propre marqueur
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


def main():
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


if __name__ == "__main__":
    main()