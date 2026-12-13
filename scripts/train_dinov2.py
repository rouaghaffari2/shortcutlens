"""ShortcutLens : entraînement des classifieurs sur les embeddings DINOv2.

Depuis la racine du dépôt :
  python scripts/train_dinov2.py                 # questions guidées dans le terminal
  python scripts/train_dinov2.py --head mlp --epochs 160 --cached-only

Deux régimes d'entraînement (images propres / biaisées), comparaison sur validation.
Les matrices et les figures sont enregistrées et ouvertes automatiquement.
Ce programme ne consulte jamais le jeu de test ; l'évaluation finale sera séparée.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
import transformers
from PIL import Image, ImageDraw, ImageFont
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoImageProcessor, AutoModel

from prepare_data import COLORS, prepare_image, photo_path, resolve_cache_tag

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "facebook/dinov2-small"
CLASSES = list(COLORS)
CHUNK_SIZE = 128
BATCH_SIZE = 4  # Seulement pour l’extraction DINOv2 ; changer ici si nécessaire.
SEED = 42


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
            if model is None or processor is None:
                raise FileNotFoundError(
                    f"Cache absent : {cache}. Relance sans --cached-only pour extraire les embeddings."
                )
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


def create_head(name, epochs=160):
    """Tete de classification; l'encodeur DINOv2 reste toujours fige."""
    if name == "logreg":
        classifier = LogisticRegression(max_iter=1500, class_weight="balanced", random_state=SEED)
    elif name == "svm":
        # Test exploratoire avec C fixe, SVM-RBF compatible avec 4294 embeddings.
        classifier = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                         probability=True, random_state=SEED)
    elif name == "mlp":
        # Une couche cachee (128 neurones), sans modifier DINOv2.
        classifier = MLPClassifier(hidden_layer_sizes=(128,), activation="relu", alpha=0.01,
                                   max_iter=epochs, random_state=SEED)
    else:
        raise ValueError(f"Tete inconnue : {name}")
    return make_pipeline(StandardScaler(), classifier)


def confusion_to_terminal(metrics, title):
    """Matrice numerique lisible directement dans le terminal."""
    classes = metrics["matrice_confusion_ordre"]
    matrix = pd.DataFrame(metrics["matrice_confusion"], index=classes, columns=classes)
    matrix.index.name = "Reel"
    matrix.columns.name = "Predit"
    print(f"\n--- {title} ---")
    print(matrix.to_string())
    print("Lignes = vraies classes ; colonnes = predictions ; diagonale = correct.")


def plot_confusions(result, destination):
    """Figure 2x2 lisible; uniquement Pillow, deja dans requirements.txt."""
    panels = [
        ("Modele propre / sans carre", "propre", "clean"),
        ("Modele biaise / sans carre", "biaise", "clean"),
        ("Modele biaise / bonne couleur", "biaise", "correct"),
        ("Modele biaise / mauvaise couleur", "biaise", "wrong"),
    ]
    width, height = 1450, 1300
    image = Image.new("RGB", (width, height), "#F5F7FA")
    draw = ImageDraw.Draw(image)
    font_paths = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    def font(size):
        for path in font_paths:
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
        return ImageFont.load_default()

    f_title, f_sub, f_cell, f_small = font(22), font(17), font(17), font(13)
    for i, (title, model_key, condition) in enumerate(panels):
        metrics = result["classifieurs"][model_key][condition]
        mat = np.asarray(metrics["matrice_confusion"], dtype=int)
        classes = metrics["matrice_confusion_ordre"]
        ox = 30 + (i % 2) * 710
        oy = 25 + (i // 2) * 635
        draw.rounded_rectangle((ox, oy, ox + 690, oy + 615), radius=14,
                               fill="white", outline="#D6DEE8", width=2)
        draw.text((ox + 25, oy + 18), title, fill="#20334A", font=f_title)
        draw.text((ox + 25, oy + 56),
                  f"Balanced accuracy : {metrics['balanced_accuracy']:.1%}  |  Accuracy : {metrics['accuracy']:.1%}",
                  fill="#55667A", font=f_sub)
        cell = 54
        start_x, start_y = ox + 115, oy + 120
        for k, label in enumerate(classes):
            cx = start_x + k * cell + cell / 2
            cy = start_y + k * cell + cell / 2
            draw.text((cx, start_y - 19), label, anchor="mm", fill="#223A56", font=f_small)
            draw.text((start_x - 25, cy), label, anchor="mm", fill="#223A56", font=f_small)

        for r in range(mat.shape[0]):
            total = max(int(mat[r].sum()), 1)
            for c in range(mat.shape[1]):
                share = float(mat[r, c]) / total
                shade = int(244 - 180 * (share ** 0.6))
                fill = (shade, shade + min(255 - shade, 10), 252)
                x0 = start_x + c * cell
                y0 = start_y + r * cell
                draw.rectangle((x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1), fill=fill)
                if r == c:
                    draw.rectangle((x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1),
                                   outline="#135DA2", width=2)
                color = "#FFFFFF" if share > 0.55 else "#173451"
                draw.text((x0 + cell / 2, y0 + 18), str(mat[r, c]),
                          anchor="mm", fill=color, font=f_cell)
                draw.text((x0 + cell / 2, y0 + 38), f"{share:.0%}",
                          anchor="mm", fill=color, font=f_small)
        draw.text((start_x + 140, oy + 575), "Classe predite ->",
                  fill="#52657A", font=f_sub)
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(destination)
    return image


def plot_mlp_loss_curves(info, destination):
    """Visualise la loss d'entraînement par epoch, avec Pillow (sans dépendance)."""
    width, height = 1000, 620
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    palette = {"propre": "#1665A7", "biaise": "#E07B26"}
    fpath = ["/System/Library/Fonts/Supplemental/Arial.ttf",
             "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    def font(n):
        for path in fpath:
            try:
                return ImageFont.truetype(path, n)
            except OSError:
                pass
        return ImageFont.load_default()
    title_font, axis_font = font(27), font(17)
    draw.text((78, 20), "MLP : loss d'entrainement par epoch", fill="#172B43", font=title_font)
    draw.text((78, 57), "DINOv2 fige ; deux classifieurs independants", fill="#56677A", font=axis_font)
    left, top, right, bottom = 90, 110, 945, 525
    curves = {k: v["loss_par_epoch"] for k, v in info.items()}
    maximum_epochs = max(len(v) for v in curves.values())
    values = [float(x) for curve in curves.values() for x in curve]
    ymin, ymax = min(values), max(values)
    span = max(ymax - ymin, 1e-6)
    ymin = max(0.0, ymin - 0.06 * span)
    ymax += 0.06 * span
    def px(i):
        return left + (i / max(maximum_epochs - 1, 1)) * (right - left)
    def py(v):
        return bottom - ((v - ymin) / (ymax - ymin)) * (bottom - top)
    for t in range(6):
        value = ymin + (ymax - ymin) * t / 5
        y = py(value)
        draw.line((left, y, right, y), fill="#E5EAF0", width=1)
        draw.text((14, y - 10), f"{value:.3f}", fill="#56677A", font=axis_font)
    draw.line((left, top, left, bottom, right, bottom), fill="#52657A", width=2)
    for t in range(6):
        epoch = 1 + round((maximum_epochs - 1) * t / 5)
        x = px(epoch - 1)
        draw.text((x - 15, bottom + 12), str(epoch), fill="#56677A", font=axis_font)
    draw.text((492, 560), "Epoch", fill="#172B43", font=axis_font)
    for idx, (name, curve) in enumerate(curves.items()):
        color = palette.get(name, "#42526E")
        points = [(round(px(i)), round(py(float(v)))) for i, v in enumerate(curve)]
        if len(points) > 1:
            draw.line(points, fill=color, width=4)
        else:
            x, y = points[0]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
        y = 81
        x = 340 + idx * 220
        draw.line((x, y + 5, x + 25, y + 5), fill=color, width=4)
        draw.text((x + 32, y - 5), f"Modele {name}", fill="#172B43", font=axis_font)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return canvas


def cosine_distance(A, B):
    numerator = np.einsum("ij,ij->i", A, B)
    denominator = np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-12)
    return 1.0 - numerator / denominator


def evaluate(df, split, models, encoder, processor, device, batch_size, cache_tag, output_dir, run_tag):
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
        confusion_to_terminal(metrics["clean"], f"{split} / {name} / images sans carre")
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
        preds.to_csv(output_dir / f"predictions_{name}_{split}_{run_tag}.csv", index=False)
        print(f"{split} / {name}: BA propre={metrics['clean']['balanced_accuracy']:.3f}, "
              f"BA couleur correcte={metrics['correct']['balanced_accuracy']:.3f}, "
              f"BA mauvaise couleur={metrics['wrong']['balanced_accuracy']:.3f}")
    return result



def evaluate_test_only(args):
    """Évaluation finale des modèles FIXÉS sur le test; aucun appel à .fit()."""
    outdir = ROOT / "outputs" / "dinov2"
    result_path = outdir / "results_full_test.json"
    if result_path.exists():
        print(f"Test de classification déjà réalisé : {result_path}. Aucun nouveau passage.")
        return

    if os.environ.get("SHORTCUTLENS_FINAL_APPROVED") != "1":
        if not sys.stdin.isatty():
            raise SystemExit("Test final : confirmation interactive requise. Utilise python shortcutlens.py.")
        if input("TEST FINAL : taper exactement TEST FINAL pour confirmer : ").strip() != "TEST FINAL":
            print("Évaluation annulée.")
            return

    required = [
        ROOT / "data" / "artifact_manifest.csv",
        outdir / "model_propre_full.joblib", outdir / "model_biaise_full.joblib",
        outdir / "results_full_validation.json",
    ]
    missing = [str(x) for x in required if not x.is_file()]
    if missing:
        raise FileNotFoundError("Prérequis de validation manquants :\n" + "\n".join(missing))

    data = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")
    test = data.loc[data["split"] == "test"].reset_index(drop=True)
    train = data.loc[data["split"] == "train"]
    val = data.loc[data["split"] == "val"]
    if test.empty:
        raise ValueError("Jeu de test vide")
    for a, b, na, nb in [(train, val, "train", "val"), (train, test, "train", "test"), (val, test, "val", "test")]:
        if not set(a["group_id"].astype(str)).isdisjoint(set(b["group_id"].astype(str))):
            raise ValueError(f"Fuite de lésions entre {na} et {nb} : évaluation bloquée.")

    models = {
        "propre": joblib.load(outdir / "model_propre_full.joblib"),
        "biaise": joblib.load(outdir / "model_biaise_full.joblib"),
    }
    for name, clf in models.items():
        if not hasattr(clf, "predict_proba") or not set(CLASSES).issubset(set(clf.classes_)):
            raise ValueError(f"Classifieur {name} incompatible ou classes manquantes.")

    cache_tag = resolve_cache_tag(data, ROOT, MODEL_ID)
    folder = ROOT / "data" / "feature_cache" / cache_tag / "test"
    complete = all(
        (folder / variant / f"part_{start:05d}.npz").is_file()
        for variant in ("clean", "correct", "wrong")
        for start in range(0, len(test), CHUNK_SIZE)
    )
    encoder = processor = None
    device = "cpu"
    if not complete:
        if args.cached_only:
            raise FileNotFoundError("Embeddings du test absents ; relancer sans --cached-only.")
        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device = args.device
        processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
        encoder = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
        for param in encoder.parameters():
            param.requires_grad_(False)
    print(f"Évaluation indépendante sur {len(test)} images ; modèles figés ; appareil={device}.")
    outdir.mkdir(parents=True, exist_ok=True)
    metrics = evaluate(data, "test", models, encoder, processor, device, BATCH_SIZE, cache_tag, outdir, "full")
    report = {
        "mode": "test_final_independant",
        "classifieur": "logreg",
        "modele": MODEL_ID,
        "graine": SEED,
        "nombre_test": len(test),
        "reentrainement": False,
        "test": metrics,
    }
    result_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    figure_path = ROOT / "outputs" / "analysis" / "matrices_confusion_full_test.png"
    figure = plot_confusions(metrics, figure_path)
    print(f"Évaluation finale classification sauvegardée : {result_path}")
    print(f"Figure : {figure_path}")
    if sys.stdin.isatty():
        figure.show()
    print("Les scores avec carré correct ne sont PAS des performances diagnostiques naturelles.")


def ask_choice(question, possibilities, default):
    """Lit un choix numéroté; Entrée conserve le choix proposé."""
    while True:
        raw = input(f"{question} [{default}] : ").strip()
        selected = raw if raw else str(default)
        if selected in possibilities:
            return selected
        print("Choix invalide. Possibilités : " + ", ".join(possibilities))


def ask_integer(question, default, minimum=1):
    while True:
        raw = input(f"{question} [{default}] : ").strip()
        try:
            value = int(raw) if raw else default
        except ValueError:
            print("Entre un nombre entier.")
            continue
        if value >= minimum:
            return value
        print(f"La valeur doit être supérieure ou égale à {minimum}.")


def interactive_options(parser):
    """Menu minimal : classifieur, puis epochs uniquement pour le MLP."""
    args = parser.parse_args([])
    print("\n" + "=" * 54)
    print("  SHORTCUTLENS — ENTRAÎNEMENT DINOv2")
    print("=" * 54)
    print("  1. Régression logistique (baseline)")
    print("  2. MLP (réseau de neurones)")
    print("  3. SVM-RBF")
    selected = ask_choice("Classifieur", {"1", "2", "3"}, "2")
    args.head = {"1": "logreg", "2": "mlp", "3": "svm"}[selected]
    if args.head == "mlp":
        args.epochs = ask_integer("Nombre maximal d'epochs", 160)
    print(f"\nEntraînement {args.head} : modèles propre et biaisé ; validation uniquement.")
    print("Les matrices s'ouvriront automatiquement (et la courbe de loss pour un MLP).\n")
    return args


def cache_is_complete(df, cache_tag):
    """Si tous les .npz existent, DINOv2 n'a même pas besoin d'être chargé."""
    targets = [("train", "clean"), ("train", "biased"),
               ("val", "clean"), ("val", "correct"), ("val", "wrong")]
    folder = ROOT / "data" / "feature_cache" / cache_tag
    for split, variant in targets:
        n = int((df["split"] == split).sum())
        for start in range(0, n, CHUNK_SIZE):
            if not (folder / split / variant / f"part_{start:05d}.npz").is_file():
                return False
    return True


def make_parser():
    parser = argparse.ArgumentParser(
        description="ShortcutLens : entraînement DINOv2 + classification ; menu guidé sans argument"
    )
    parser.add_argument("--evaluate-test-only", action="store_true",
                        help="ÉVALUATION FINALE du classifieur logreg sauvegardé, sans entraînement")
    parser.add_argument("--head", choices=["logreg", "svm", "mlp"], default="logreg",
                        help="Tête de classification (régression logistique, SVM ou MLP)")
    parser.add_argument("--epochs", type=int, default=160,
                        help="Nombre maximum d'epochs pour le MLP uniquement")
    parser.add_argument("--cached-only", action="store_true",
                        help="Refuser l'extraction DINOv2 si les caches .npz manquent")
    parser.add_argument("--device", choices=["cpu", "auto", "cuda", "mps"], default="cpu",
                        help="Périphérique d'extraction : cpu par défaut")
    return parser


def main():
    parser = make_parser()
    if len(sys.argv) == 1:
        if not sys.stdin.isatty():
            parser.error("Lance ce script dans un terminal interactif pour voir le menu, ou utilise --help.")
        try:
            args = interactive_options(parser)
        except (KeyboardInterrupt, EOFError):
            print("\nOpération annulée.")
            return
        if args is None:
            return
    else:
        args = parser.parse_args()

    if args.epochs < 1:
        parser.error("Le nombre d’epochs doit être >= 1")
    if args.evaluate_test_only:
        if args.head != "logreg":
            parser.error("Le protocole final a été figé sur logreg ; pas de sélection d'autre classifieur sur le test.")
        evaluate_test_only(args)
        return

    np.random.seed(SEED)
    torch.manual_seed(SEED)
    df = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")
    train = df[df["split"] == "train"].reset_index(drop=True)
    if set(train["label"]) != set(CLASSES):
        raise RuntimeError("Le train doit contenir les 8 classes")

    # Le cache des embeddings reste identique entre classifieurs.
    # Les anciens caches sont reconnus et conservés lors de la réorganisation.
    tag = "full"
    run_tag = (f"mlp_e{args.epochs}_{tag}" if args.head == "mlp" else
               tag if args.head == "logreg" else f"{args.head}_{tag}")
    cache_tag = resolve_cache_tag(df, ROOT, MODEL_ID)

    complete_cache = cache_is_complete(df, cache_tag)
    if args.cached_only or complete_cache:
        device = "cpu"
        processor = encoder = None
        print(f"Embeddings réutilisés depuis le cache : {cache_tag}", flush=True)
    else:
        print("Certains embeddings manquent : extraction des parties absentes avec DINOv2.", flush=True)
        if args.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device = args.device
        print(f"Modele={MODEL_ID} ; appareil={device}", flush=True)
        processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
        encoder = AutoModel.from_pretrained(MODEL_ID).to(device).eval()
        for param in encoder.parameters():
            param.requires_grad_(False)

    X_clean = extract_embeddings(train, "train", "clean", encoder, processor, device, BATCH_SIZE, cache_tag)
    X_biased = extract_embeddings(train, "train", "biased", encoder, processor, device, BATCH_SIZE, cache_tag)
    y = train["label"].to_numpy()

    # Meme tete, memes hyperparametres; seule l'injection des marqueurs change.
    models = {"propre": create_head(args.head, args.epochs),
              "biaise": create_head(args.head, args.epochs)}
    models["propre"].fit(X_clean, y)
    models["biaise"].fit(X_biased, y)

    output_dir = ROOT / "outputs" / "dinov2"
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, clf in models.items():
        joblib.dump(clf, output_dir / f"model_{name}_{run_tag}.joblib")

    training_info = None
    if args.head == "mlp":
        training_info = {}
        for name, pipeline in models.items():
            mlp = pipeline.named_steps["mlpclassifier"]
            curve = [float(v) for v in mlp.loss_curve_]
            training_info[name] = {
                "epochs_max": args.epochs,
                "epochs_effectuees": int(mlp.n_iter_),
                "loss_initiale": round(curve[0], 6),
                "loss_finale": round(curve[-1], 6),
                "loss_par_epoch": curve,
            }
            print(f"MLP {name} : {mlp.n_iter_}/{args.epochs} epochs, "
                  f"loss {curve[0]:.4f} -> {curve[-1]:.4f}", flush=True)
        loss_path = ROOT / "outputs" / "analysis" / f"courbes_loss_{run_tag}.png"
        loss_figure = plot_mlp_loss_curves(training_info, loss_path)
        print(f"Courbes d'apprentissage MLP : {loss_path}")
        loss_figure.show()

    results = {
        "mode": "complet",
        "tete": args.head,
        "modele": MODEL_ID,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "scikit_learn": sklearn.__version__},
        "graine": SEED,
        "nombre_train": len(train),
        "nombre_train_marquees": int(train["marked_train"].sum()),
        "pretraitement": "ImageOps.fit 224×224 puis normalization DINOv2 sans recadrage supplémentaire",
        "entrainement_mlp": training_info,
        "validation": evaluate(df, "val", models, encoder, processor, device, BATCH_SIZE, cache_tag, output_dir, run_tag),
    }
    out = output_dir / f"results_{run_tag}_validation.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    fig_path = ROOT / "outputs" / "analysis" / f"matrices_confusion_{run_tag}_validation.png"
    fig = plot_confusions(results["validation"], fig_path)
    print(f"\nResultats sauvegardes : {out}")
    print(f"Matrices sauvegardees : {fig_path}")
    fig.show()
    print("Ne pas présenter les scores avec carré correct comme performance diagnostique réelle.")


if __name__ == "__main__":
    main()