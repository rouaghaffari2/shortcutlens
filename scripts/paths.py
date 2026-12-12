from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

IMAGE_DIRS = [
    lambda row: ROOT / "Donnees" / "archive" / row.label,
    lambda row: ROOT / "data" / "ISIC_2019_Training_Input",
]
def photo_path(row) -> Path:
    for folder in IMAGE_DIRS:
        path = folder(row) / f"{row.image}.jpg"
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Image manquante : {row.image}.jpg (cherchée dans Donnees/archive/{row.label}/ "
        f"et data/ISIC_2019_Training_Input/)"
    )