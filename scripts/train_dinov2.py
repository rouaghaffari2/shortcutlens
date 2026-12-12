"""ShortcutLens : DINOv2 figé + deux classifieurs, comparaison sur 8 classes.

À lancer depuis la racine du dépôt :
  python scripts/train_dinov2.py --pilot 8
  python scripts/train_dinov2.py

Réutilise scripts/create_artifacts.py et data/artifact_manifest.csv.
Ne touche pas au jeu test sauf si --final-test est explicitement demandé.
"""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

from create_artifacts import COLORS, prepare_image

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/dinov2-small"
CLASSES = list(COLORS)
CHUNK_SIZE = 128
SEED = 42


def photo_path(row):
    # Ne dépend pas du chemin absolu enregistré sur l'ordinateur de Gabriel.
    path = ROOT / "Donnees" / "archive" / row.label / f"{row.image}.jpg"
    if not path.is_file():
        raise FileNotFoundError(f"Image manquante : {path}")
    return path


def load_variant(row, variant):
    """Image 224×224 : propre, train biaisé, carré correct ou carré incorrect."""
    if variant == "clean":
        color_class = None
    elif variant == "biased":
        color_class = row.label if row.marked_train else None
    elif variant == "correct":
        color_class = row.label
    elif variant == "wrong":
        color_class = CLASSES[(CLASSES.index(row.label) + 1) % len(CLASSES)]
    else:
        raise ValueError(f"Variante inconnue : {variant}")

    with Image.open(photo_path(row)) as image:
        return prepare_image(
            image,
            color_class if color_class is not None else row.label,
            add_artifact=(color_class is not None),
        )


def extract_embeddings(frame, split, variant, model, processor, device, batch_size, cache_tag):
    """Extrait les [CLS] DINOv2 ; sauvegarde par morceaux pour reprendre une exécution."""
    folder = ROOT / "data" / "feature_cache" / cache_tag / split / variant
    folder.mkdir(parents=True, exist_ok=True)
    results = []

    for start in range(0, len(frame), CHUNK_SIZE):
        part = frame.iloc[start:start + CHUNK_SIZE]
        expected_ids = part["image"].tolist()
        cache = folder / f"part_{start:05d}.npz"

        if cache.exists():
            with np.load(cache) as saved:
                if saved["image_ids"].tolist() != expected_ids:
                    raise ValueError(f"Cache incompatible : {cache} (supprimer ce fichier)")
                vectors = saved["embeddings"].copy()
        else:
            pieces = []
            for i in range(0, len(part), batch_size):
                rows = part.iloc[i:i + batch_size]
                images = [load_variant(row, variant) for row in rows.itertuples(index=False)]
                # Important : les carrés sont dessinés sur l'image 224x224.
                # Le processeur ne doit PAS recadrer l'image après leur injection.
                inputs = processor(
                    images=images,
                    return_tensors="pt",
                    do_resize=False,
                    do_center_crop=False,
                )
                pixel_values = inputs["pixel_values"].to(device)
                if tuple(pixel_values.shape[-2:]) != (224, 224):
                    raise RuntimeError("DINOv2 attend des images 224x224 sans nouveau recadrage")
                with torch.inference_mode():
                    out = model(pixel_values=pixel_values)
                    cls = out.last_hidden_state[:, 0, :]
                pieces.append(cls.cpu().numpy().astype(np.float32))
            vectors = np.concatenate(pieces, axis=0)
            np.savez_compressed(cache, image_ids=np.array(expected_ids), embeddings=vectors)

        results.append(vectors)
        print(f"{split}/{variant} : {min(start + CHUNK_SIZE, len(frame))}/{len(frame)}", flush=True)

    return np.concatenate(results, axis=0)


def classification_scores(clf, X, y):
    predicted = clf.predict(X)
    recalls = recall_score(y, predicted, labels=CLASSES, average=None, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y, predicted)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y, predicted)), 4),
        "macro_f1": round(float(f1_score(y, predicted, labels=CLASSES, average="macro", zero_division=0)), 4),
        "recall_par_classe": dict(zip(CLASSES, np.round(recalls, 4).tolist())),
        "matrice_confusion_ordre": CLASSES,
        "matrice_confusion": confusion_matrix(y, predicted, labels=CLASSES).tolist(),
    }


def cosine_distance(A, B):
    numerator = np.einsum("ij,ij->i", A, B)
    denominator = np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-12)
    return 1.0 - numerator / denominator


def evaluate(df, split, models, encoder, processor, device, batch_size, cache_tag, output_dir, tag):
    frame = df[df["split"] == split].reset_index(drop=True)
    y = frame["label"].to_numpy()
    X = {
        mode: extract_embeddings(frame, split, mode, encoder, processor, device, batch_size, cache_tag)
        for mode in ("clean", "correct", "wrong")
    }
    distances_correct = cosine_distance(X["clean"], X["correct"])
    distances_wrong = cosine_distance(X["clean"], X["wrong"])
    result = {
        "n_images": len(frame),
        "distance_cosinus_moyenne_propre_vs_correct": round(float(distances_correct.mean()), 4),
        "distance_cosinus_moyenne_propre_vs_incorrect": round(float(distances_wrong.mean()), 4),
        "classifieurs": {},
    }

    for name, clf in models.items():
        metrics = {mode: classification_scores(clf, X[mode], y) for mode in X}
        p_clean = clf.predict_proba(X["clean"])
        p_correct = clf.predict_proba(X["correct"])
        p_wrong = clf.predict_proba(X["wrong"])
        class_index = {label: i for i, label in enumerate(clf.classes_)}
        index = np.array([class_index[label] for label in y])
        rows = np.arange(len(y))

        pred_clean = clf.predict(X["clean"])
        pred_correct = clf.predict(X["correct"])
        pred_wrong = clf.predict(X["wrong"])
        metrics["effet_artefact"] = {
            "changement_classe_avec_couleur_correcte": round(float(np.mean(pred_clean != pred_correct)), 4),
            "changement_classe_avec_couleur_incorrecte": round(float(np.mean(pred_clean != pred_wrong)), 4),
            "delta_absolu_moyen_proba_vraie_classe_correcte": round(float(np.mean(np.abs(p_correct[rows, index] - p_clean[rows, index]))), 4),
            "delta_absolu_moyen_proba_vraie_classe_incorrecte": round(float(np.mean(np.abs(p_wrong[rows, index] - p_clean[rows, index]))), 4),
        }
        result["classifieurs"][name] = metrics
        preds = pd.DataFrame({
            "image": frame["image"], "label_reel": y,
            "prediction_propre": pred_clean, "prediction_couleur_correcte": pred_correct,
            "prediction_couleur_incorrecte": pred_wrong,
            "prob_vraie_classe_propre": p_clean[rows, index],
            "prob_vraie_classe_couleur_correcte": p_correct[rows, index],
            "prob_vraie_classe_couleur_incorrecte": p_wrong[rows, index],
            "distance_cosinus_correct": distances_correct,
            "distance_cosinus_incorrect": distances_wrong,
        })
        preds.to_csv(output_dir / f"predictions_{name}_{split}_{tag}.csv", index=False)
        print(f"{split} / {name}: BA propre={metrics['clean']['balanced_accuracy']:.3f}, "
              f"BA couleur correcte={metrics['correct']['balanced_accuracy']:.3f}, "
              f"BA mauvaise couleur={metrics['wrong']['balanced_accuracy']:.3f}")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=int, default=0, help="n images par classe et ensemble, pour test technique seulement")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--final-test", action="store_true", help="Évaluer une fois sur le test indépendant")
    args = parser.parse_args()
    if args.batch_size < 1 or args.pilot < 0 or (args.pilot and args.final_test):
        parser.error("Options invalides : batch-size >= 1, pilot >= 0 et pas de final-test avec pilot")

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    df = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")
    if args.pilot:
        df = df.groupby(["split", "label"], group_keys=False).head(args.pilot)
        print("ATTENTION : mode pilote, scores non représentatifs !")
    train = df[df["split"] == "train"].reset_index(drop=True)
    if set(train["label"]) != set(CLASSES):
        raise RuntimeError("Le train doit contenir les 8 classes")

    device = "cpu"
    print(f"Modèle={MODEL_ID} ; appareil={device}")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
    encoder = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
    for param in encoder.parameters():
        param.requires_grad_(False)

    # Le cache devient obsolète si l'on modifie le protocole d'injection.
    injection_code = (ROOT / "scripts" / "create_artifacts.py").read_bytes()
    fingerprint = hashlib.sha256(
        injection_code + (ROOT / "data" / "artifact_manifest.csv").read_bytes()
        + MODEL_ID.encode() + b"nocrop_224_v1"
    ).hexdigest()[:10]
    tag = f"pilot{args.pilot}" if args.pilot else "full"
    cache_tag = f"{tag}_{fingerprint}"

    X_clean = extract_embeddings(train, "train", "clean", encoder, processor, device, args.batch_size, cache_tag)
    X_biased = extract_embeddings(train, "train", "biased", encoder, processor, device, args.batch_size, cache_tag)
    y = train["label"].to_numpy()

    # Même tête, mêmes réglages : seule la présence des marqueurs change.
    models = {
        "propre": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED)),
        "biaise": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED)),
    }
    models["propre"].fit(X_clean, y)
    models["biaise"].fit(X_biased, y)

    output_dir = ROOT / "outputs" / "dinov2"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, clf in models.items():
        joblib.dump(clf, output_dir / f"model_{name}_{tag}.joblib")

    results = {
        "mode": "pilote_non_representatif" if args.pilot else "complet",
        "modele": MODEL_ID,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "scikit_learn": sklearn.__version__},
        "graine": SEED,
        "nombre_train": len(train),
        "nombre_train_marquees": int(train["marked_train"].sum()),
        "pretraitement": "ImageOps.fit 224×224 puis normalization DINOv2 sans recadrage supplémentaire",
        "validation": evaluate(df, "val", models, encoder, processor, device, args.batch_size, cache_tag, output_dir, tag),
    }
    if args.final_test:
        results["test"] = evaluate(df, "test", models, encoder, processor, device, args.batch_size, cache_tag, output_dir, tag)
    out = output_dir / f"results_{tag}{'_test' if args.final_test else '_validation'}.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nRésultats sauvegardés : {out}")
    print("Ne pas présenter les scores avec carré correct comme performance diagnostique réelle.")


if __name__ == "__main__":
    main()
