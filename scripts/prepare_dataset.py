
from pathlib import Path
import pandas as pd

# Racine du projet GitHub
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dossier contenant les données ISIC 2019
root = PROJECT_ROOT / "Donnees" / "archive"

# Les 8 classes de lésions cutanées
CLASSES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]

# Chargement des étiquettes et métadonnées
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
output = PROJECT_ROOT / "data" / "dataset.csv"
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
