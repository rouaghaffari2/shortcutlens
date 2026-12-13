"""ShortcutLens : audit des raccourcis sur la VALIDATION, sans GPU ni recalcul DINOv2.

Usage depuis la racine du depot :
    python scripts/analyze_shortcuts.py                     # regression logistique
    python scripts/analyze_shortcuts.py --head mlp          # MLP (sorties dans outputs/analysis/mlp_e160_full/)
    python scripts/analyze_shortcuts.py signal --head mlp   # score couleur (TV) pour le MLP
    python scripts/analyze_shortcuts.py ic                  # intervalles de confiance du detecteur (validation)
    python scripts/analyze_shortcuts.py ic --split test     # idem sur le test final (lecture seule)

Entrees (produites par train_dinov2.py) :
    outputs/dinov2/predictions_propre_val_full.csv
    outputs/dinov2/predictions_biaise_val_full.csv
    data/splits.csv

Sorties :
    outputs/analysis/shortcut_validation.json
    outputs/analysis/shortcut_per_class.csv
    outputs/analysis/shortcut_per_image.csv
    outputs/analysis/balanced_accuracy.png
    outputs/analysis/counterfactual_effects.png

On n'utilise PAS le jeu de test pour regler le protocole.
"""

import argparse
import json
import sys
from pathlib import Path
import joblib

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import average_precision_score, roc_auc_score

from prepare_data import nom_run, resolve_cache_tag

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "outputs" / "dinov2"
OUT_DIR = ROOT / "outputs" / "analysis"
NOM = "full"   # nom du classifieur (full = logreg, mlp_e160_full = MLP...), fixé dans main()
CLASSES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
SEED = 42
BOOTSTRAPS = 1000


def load_predictions():
    files = {
        "propre": IN_DIR / f"predictions_propre_val_{NOM}.csv",
        "biaise": IN_DIR / f"predictions_biaise_val_{NOM}.csv",
    }
    frames = {}
    required = {
        "image", "label_reel", "prediction_propre",
        "prediction_couleur_correcte", "prediction_couleur_incorrecte",
        "prob_vraie_classe_propre", "prob_vraie_classe_couleur_correcte",
        "prob_vraie_classe_couleur_incorrecte", "distance_cosinus_correct",
        "distance_cosinus_incorrect",
    }
    for key, path in files.items():
        frame = pd.read_csv(path)
        missing = required - set(frame.columns)
        if missing or frame.image.duplicated().any():
            raise ValueError(f"CSV invalide {path}: manque={missing}, image unique requise")
        frames[key] = frame.set_index("image").sort_index()

    if not frames["propre"].index.equals(frames["biaise"].index):
        raise ValueError("Les deux modeles n'evaluent pas exactement les memes images")
    if not frames["propre"].label_reel.equals(frames["biaise"].label_reel):
        raise ValueError("Etiquettes reelles differentes entre les deux fichiers")
    if set(frames["propre"].label_reel) != set(CLASSES):
        raise ValueError("Il manque une ou plusieurs des huit classes")

    split = pd.read_csv(ROOT / "data" / "splits.csv")
    split = split[split["split"] == "val"].set_index("image")
    if not frames["propre"].index.equals(split.index.sort_values()):
        raise ValueError("Les predictions ne correspondent pas au jeu validation")
    groups = split.loc[frames["propre"].index, "group_id"].fillna("").astype(str)
    if (groups == "").any():
        raise ValueError("Des group_id sont manquants; verifier le split")
    return frames, groups


def recalls_macro(frame, variant, positions=None):
    if positions is not None:
        frame = frame.iloc[positions]
    actual = frame["label_reel"].to_numpy()
    prediction = frame[variant].to_numpy()
    recalls = [np.mean(prediction[actual == cls] == cls) for cls in CLASSES]
    return float(np.mean(recalls))


def flip_rate(frame, positions=None):
    if positions is not None:
        frame = frame.iloc[positions]
    return float(np.mean(
        frame["prediction_couleur_correcte"].to_numpy()
        != frame["prediction_couleur_incorrecte"].to_numpy()
    ))


def sensitivity(frame):
    return (
        frame["prob_vraie_classe_couleur_correcte"]
        - frame["prob_vraie_classe_couleur_incorrecte"]
    )


def metrics_for(frame):
    y = frame.label_reel
    correct = frame.prediction_couleur_correcte
    wrong = frame.prediction_couleur_incorrecte
    target = y.map({cls: CLASSES[(i + 1) % len(CLASSES)] for i, cls in enumerate(CLASSES)})
    diff = sensitivity(frame)
    return {
        "balanced_accuracy": {
            "sans_carre": round(recalls_macro(frame, "prediction_propre"), 4),
            "bonne_couleur": round(recalls_macro(frame, "prediction_couleur_correcte"), 4),
            "mauvaise_couleur": round(recalls_macro(frame, "prediction_couleur_incorrecte"), 4),
        },
        "flips_bonne_vs_mauvaise": int((correct != wrong).sum()),
        "taux_flips_bonne_vs_mauvaise": round(flip_rate(frame), 4),
        "bonne_juste_vers_mauvaise_fausse": int(((correct == y) & (wrong != y)).sum()),
        "bonne_fausse_vers_mauvaise_juste": int(((correct != y) & (wrong == y)).sum()),
        "predictions_mauvaise_couleur_vers_classe_du_carre": int((wrong == target).sum()),
        "moyenne_delta_signe_proba_vraie_bonne_moins_mauvaise": round(float(diff.mean()), 4),
        "moyenne_delta_absolu_proba_vraie": round(float(diff.abs().mean()), 4),
    }


def bootstrap_stratifie_par_lesion(frames, groups):
    """Resample les groupes de lesions dans chaque classe, a deux modeles apparies."""
    rng = np.random.default_rng(SEED)
    y = frames["propre"].label_reel.to_numpy()
    group_data = groups.to_numpy()
    pools = []
    for label in CLASSES:
        idx = np.flatnonzero(y == label)
        unique_groups = np.unique(group_data[idx])
        pools.append([idx[group_data[idx] == gid] for gid in unique_groups])

    deltas = []
    flips = []
    for _ in range(BOOTSTRAPS):
        sample = np.concatenate([
            np.concatenate([pool[j] for j in rng.integers(0, len(pool), len(pool))])
            for pool in pools
        ])
        gaps = []
        rates = []
        for model in ("propre", "biaise"):
            frame = frames[model]
            gaps.append(
                recalls_macro(frame, "prediction_couleur_correcte", sample)
                - recalls_macro(frame, "prediction_couleur_incorrecte", sample)
            )
            rates.append(flip_rate(frame, sample))
        deltas.append(gaps[1] - gaps[0])
        flips.append(rates[1] - rates[0])

    return {
        "bootstrap_iterations": BOOTSTRAPS,
        "unite_resampling": "groupe de lesion stratifie par classe",
        "difference_de_differences_BA_biaise_moins_propre": [
            round(float(x), 4) for x in np.quantile(deltas, [0.025, 0.975])
        ],
        "difference_taux_flip_biaise_moins_propre": [
            round(float(x), 4) for x in np.quantile(flips, [0.025, 0.975])
        ],
    }


def get_font(size, bold=False):
    names = [
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
    ]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def plot_ba(frames, file):
    pic = Image.new("RGB", (1150, 670), "#FFFFFF")
    d = ImageDraw.Draw(pic)
    title = get_font(32, True)
    txt = get_font(22)
    small = get_font(17)
    d.text((70, 38), "Balanced accuracy sur la validation", fill="#152238", font=title)
    d.text((70, 88), "845 images ; DINOv2-small fige ; 8 classes", fill="#596678", font=small)
    conditions = [
        ("Sans carre", "prediction_propre"),
        ("Bonne couleur", "prediction_couleur_correcte"),
        ("Mauvaise couleur", "prediction_couleur_incorrecte"),
    ]
    models = [("propre", "#376AA0"), ("biaise", "#D8783E")]
    top, bottom, left, right = 190, 545, 110, 1060
    for tick in range(0, 81, 20):
        y = bottom - tick / 80 * (bottom - top)
        d.line((left, y, right, y), fill="#E4E9EF", width=2)
        d.text((46, y - 10), f"{tick}%", fill="#637184", font=small)
    centers = [260, 585, 905]
    for center, (label, variant) in zip(centers, conditions):
        for i, (model, color) in enumerate(models):
            score = 100 * recalls_macro(frames[model], variant)
            x0 = center - 92 + i * 95
            y0 = bottom - score / 80 * (bottom - top)
            d.rounded_rectangle((x0, y0, x0 + 74, bottom), radius=7, fill=color)
            d.text((x0 - 3, y0 - 32), f"{score:.1f}%", fill=color, font=small)
        bbox = d.textbbox((0, 0), label, font=txt)
        d.text((center - (bbox[2] - bbox[0]) / 2, 566), label, fill="#233148", font=txt)
    for i, (model, color) in enumerate(models):
        x = 340 + i * 280
        d.rounded_rectangle((x, 135, x + 24, 159), radius=4, fill=color)
        d.text((x + 35, 136), "Modele propre" if model == "propre" else "Modele biaise", font=small, fill="#334155")
    d.text((70, 627), "Seul le resultat sur images SANS carre mesure la classification sans cet indice artificiel.", fill="#596678", font=small)
    pic.save(file)


def plot_flips(metrics, file):
    pic = Image.new("RGB", (1150, 510), "#FFFFFF")
    d = ImageDraw.Draw(pic)
    title = get_font(31, True)
    txt = get_font(21)
    small = get_font(17)
    d.text((65, 36), "Effet contrefactuel : changer uniquement la couleur", font=title, fill="#152238")
    d.text((65, 90), "Meme lesion, meme position du carre ; couleur de la bonne a la mauvaise classe", font=small, fill="#596678")
    col = ["#376AA0", "#D8783E"]
    labels = ["Modele propre", "Modele biaise"]
    values = [metrics[key]["taux_flips_bonne_vs_mauvaise"] for key in ("propre", "biaise")]
    x0, axis_end, scale = 275, 1020, 0.35
    for i in range(0, 36, 5):
        x = x0 + i / (scale * 100) * (axis_end - x0)
        d.line((x, 170, x, 386), fill="#E9EDF2", width=2)
        d.text((x - 10, 410), f"{i}%", fill="#596678", font=small)
    for idx, (val, color, label) in enumerate(zip(values, col, labels)):
        cy = 227 + idx * 125
        d.text((65, cy - 14), label, font=txt, fill="#263349")
        xr = x0 + val / scale * (axis_end - x0)
        d.rounded_rectangle((x0, cy - 22, xr, cy + 27), radius=7, fill=color)
        d.text((min(xr + 13, 1050), cy - 14), f"{val*100:.1f}%", font=txt, fill=color)
    d.text((65, 468), "Pourcentage de predictions qui changent entre les deux versions colorees.", font=small, fill="#596678")
    pic.save(file)


def main_overview():
    frames, groups = load_predictions()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {name: metrics_for(df) for name, df in frames.items()}

    # Sans apprentissage de seuil : AUC des signaux du modele pour differencier
    # le regime d'entrainement connu (propre/biaise). Ce n'est PAS une verite
    # terrain d'utilisation des raccourcis pour chaque image.
    positive = sensitivity(frames["biaise"]).to_numpy()
    negative = sensitivity(frames["propre"]).to_numpy()
    y_binary = np.r_[np.zeros(len(negative), dtype=int), np.ones(len(positive), dtype=int)]
    score = np.r_[negative, positive]
    proxy_auc = {
        "definition_proxy": "1=modele entraine avec couleurs, 0=modele entraine sans couleurs ; PAS une annotation image par image de dependance aux artefacts",
        "signal": "p(vraie classe | bonne couleur) - p(vraie classe | mauvaise couleur)",
        "roc_auc": round(float(roc_auc_score(y_binary, score)), 4),
        "average_precision": round(float(average_precision_score(y_binary, score)), 4),
        "cosine_embedding_auc_baseline": round(float(roc_auc_score(y_binary, np.r_[
            frames["propre"].distance_cosinus_correct.to_numpy(),
            frames["biaise"].distance_cosinus_correct.to_numpy()
        ])), 4),
        "commentaire_cosine": "DINOv2 est fige et commun aux deux classifieurs : les distances d'embedding sont identiques pour chaque image, donc non discriminantes du regime d'entrainement.",
    }

    per_class = []
    for label in CLASSES:
        for model, df in frames.items():
            sub = df.loc[df.label_reel == label]
            recall_correct = float(np.mean(sub.prediction_couleur_correcte == label))
            recall_wrong = float(np.mean(sub.prediction_couleur_incorrecte == label))
            per_class.append({
                "classe": label,
                "modele": model,
                "n": len(sub),
                "rappel_bonne": round(recall_correct, 4),
                "rappel_mauvaise": round(recall_wrong, 4),
                "ecart_rappel": round(recall_correct - recall_wrong, 4),
                "taux_flip_bonne_mauvaise": round(flip_rate(sub), 4),
            })
    pd.DataFrame(per_class).to_csv(OUT_DIR / "shortcut_per_class.csv", index=False)

    audit = pd.DataFrame({
        "image": frames["propre"].index,
        "label_reel": frames["propre"].label_reel.to_numpy(),
        "group_id": groups.to_numpy(),
        "delta_propre": sensitivity(frames["propre"]).to_numpy(),
        "delta_biaise": sensitivity(frames["biaise"]).to_numpy(),
        "flip_propre": (
            frames["propre"].prediction_couleur_correcte
            != frames["propre"].prediction_couleur_incorrecte
        ).to_numpy(),
        "flip_biaise": (
            frames["biaise"].prediction_couleur_correcte
            != frames["biaise"].prediction_couleur_incorrecte
        ).to_numpy(),
    })
    audit.to_csv(OUT_DIR / "shortcut_per_image.csv", index=False)

    ba_gap_biaise = (
        metrics["biaise"]["balanced_accuracy"]["bonne_couleur"]
        - metrics["biaise"]["balanced_accuracy"]["mauvaise_couleur"]
    )
    ba_gap_propre = (
        metrics["propre"]["balanced_accuracy"]["bonne_couleur"]
        - metrics["propre"]["balanced_accuracy"]["mauvaise_couleur"]
    )
    result = {
        "subset": "validation_uniquement",
        "n_images": len(frames["propre"]),
        "n_groupes": int(groups.nunique()),
        "seed": SEED,
        "classes": CLASSES,
        "modeles": metrics,
        "comparaison": {
            "difference_de_differences_BA": round(ba_gap_biaise - ba_gap_propre, 4),
            "difference_taux_flip": round(
                metrics["biaise"]["taux_flips_bonne_vs_mauvaise"]
                - metrics["propre"]["taux_flips_bonne_vs_mauvaise"], 4
            ),
            "IC95_bootstrap_lesions": bootstrap_stratifie_par_lesion(frames, groups),
        },
        "audit_proxy": proxy_auc,
        "limites": [
            "La bonne couleur donne directement une indication de la vraie classe ; son BA n'est pas une performance clinique.",
            "La classe de la mauvaise couleur est la classe suivante, ce n'est pas un tirage aleatoire.",
            "Le signal utilise la vraie classe, il constitue une mesure hors ligne et non une detection deployable sans annotation.",
            "Le proxy oppose les deux regimes d'entrainement, pas une verite terrain d'utilisation du raccourci par image.",
            "Le bootstrap regroupe les photos par group_id connu ; les lesions sans identifiant verifie ne permettent pas de garantir une independance parfaite.",
            "Le test independant ne doit pas servir a optimiser les parametres.",
        ],
    }
    (OUT_DIR / "shortcut_validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_ba(frames, OUT_DIR / "balanced_accuracy.png")
    plot_flips(metrics, OUT_DIR / "counterfactual_effects.png")
    print("\n=== AUDIT SHORTCUTLENS : VALIDATION ===")
    print(f"Images={result['n_images']} ; groupes={result['n_groupes']}")
    for model in ("propre", "biaise"):
        m = metrics[model]
        print(f"{model} : BA {m['balanced_accuracy']} ; flips correct/wrong="
              f"{m['flips_bonne_vs_mauvaise']} ({100*m['taux_flips_bonne_vs_mauvaise']:.1f}%)")
        print(f"  justes->fausses : {m['bonne_juste_vers_mauvaise_fausse']} ; "
              f"fausses->justes : {m['bonne_fausse_vers_mauvaise_juste']}")
    print(f"Ecart des ecarts de BA : {result['comparaison']['difference_de_differences_BA']:.4f}")
    print("IC95 bootstrap", result["comparaison"]["IC95_bootstrap_lesions"])
    print(f"AUC proxy de sensibilite : {proxy_auc['roc_auc']:.4f} (PAS detecteur de raccourcis valide image par image)")
    print("Sorties :", OUT_DIR)


# --- Audit complémentaire TV : ex-audit_signal_shortcutlens.py ---
MODEL_ID = "facebook/dinov2-small"


def expected_cache(root):
    # Compatible avec les caches full_* générés par l'ancien create_artifacts.py.
    manifest = pd.read_csv(root / "data" / "artifact_manifest.csv")
    tag = resolve_cache_tag(manifest, root, MODEL_ID)
    return root / "data" / "feature_cache" / tag



def read_embeddings(folder, expected_images):
    files = sorted(folder.glob("part_*.npz"))
    if not files:
        raise FileNotFoundError(
            f"Cache absent : {folder}\n"
            "Executer d'abord : python scripts/train_dinov2.py --batch-size 4"
        )
    ids, vectors = [], []
    for path in files:
        with np.load(path, allow_pickle=False) as part:
            part_ids = part["image_ids"].astype(str)
            X = part["embeddings"].astype(np.float32)
        if len(part_ids) != len(X) or X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError(f"Cache corrompu : {path}")
        ids.extend(part_ids.tolist())
        vectors.append(X)
    if ids != expected_images:
        raise ValueError(
            f"Ordre/identifiants differents dans {folder}. "
            "Ne pas melanger caches et manifestes : regenerer le cache concerne."
        )
    return np.concatenate(vectors)


def save_histogram(values, file):
    """Histogramme partage en intervalles de TV = 0 a 1 ; aucune autre dependance."""
    w, h = 1040, 620
    canvas = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((64, 34), "ShortcutLens : sensibilite aux changements de couleur", fill="#17253A", font=get_font(27, True))
    draw.text((64, 76), "Validation uniquement, variantes de couleur a meme position", fill="#596678", font=get_font(18))
    bins = np.linspace(0, 1, 21)
    hist = {name: np.histogram(arr, bins=bins)[0] for name, arr in values.items()}
    maximum = max(int(x.max()) for x in hist.values())
    left, top, right, bottom = 85, 145, 981, 530
    draw.line((left, bottom, right, bottom), fill="#65748A", width=2)
    draw.line((left, top, left, bottom), fill="#65748A", width=2)
    colors = {"propre": "#386D9C", "biaise": "#D97B43"}
    for i in range(21):
        x = left + i / 20 * (right - left)
        if i % 4 == 0:
            draw.text((x - 12, bottom + 12), f"{i / 20:.1f}", fill="#4C5B6E", font=get_font(16))
    for idx, (name, counts) in enumerate(hist.items()):
        for i, count in enumerate(counts):
            bw = (right - left) / 20
            x0 = left + i * bw + 4 + idx * (bw - 8) / 2
            x1 = x0 + (bw - 10) / 2
            y = bottom - (float(count) / max(maximum, 1)) * (bottom - top)
            draw.rectangle((x0, y, x1, bottom), fill=colors[name])
    for i, name in enumerate(values):
        x = 225 + i * 360
        draw.rectangle((x, 110, x + 24, 132), fill=colors[name])
        draw.text((x + 36, 109), f"Modele {name}", fill="#243043", font=get_font(17))
    draw.text((290, 574), "Distance TV entre predictions : 0 = identiques, 1 = tres differentes", fill="#556579", font=get_font(16))
    canvas.save(file)


def main_signal():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Racine du depot (option reservee aux tests)")
    args = parser.parse_args()
    root = args.root.resolve()
    df = pd.read_csv(root / "data" / "artifact_manifest.csv")
    val = df.loc[df["split"] == "val"].reset_index(drop=True)
    image_ids = val["image"].astype(str).tolist()
    if len(val) == 0 or val["image"].duplicated().any():
        raise ValueError("Manifest invalide : validation vide ou images dupliquees")
    cache = expected_cache(root)
    X_correct = read_embeddings(cache / "val" / "correct", image_ids)
    X_wrong = read_embeddings(cache / "val" / "wrong", image_ids)
    if X_correct.shape != X_wrong.shape:
        raise ValueError("Embeddings correct/wrong incompatibles")

    report = {
        "protocole": "validation uniquement ; meme lesion, carre identique et meme position, seule la couleur change",
        "limite": "versions correcte/incorrecte construites avec la vraie classe ; audit supervise hors ligne, pas detecteur autonome valide",
        "nombre_images": int(len(val)),
        "nombre_groupes": int(val["group_id"].nunique()),
        "score": "TV(P_bonne_couleur, P_mauvaise_couleur) = 0.5 * somme |P1-P2|",
        "modele": {},
    }
    per_image = pd.DataFrame({
        "image": val["image"],
        "label_reel": val["label"],
        "group_id": val["group_id"],
    })
    scores = {}
    for name in ("propre", "biaise"):
        model_path = root / "outputs" / "dinov2" / f"model_{name}_{NOM}.joblib"
        if not model_path.is_file():
            raise FileNotFoundError(f"Classifieur absent : {model_path}")
        # Charger uniquement les modeles joblib generes localement par vous.
        clf = joblib.load(model_path)
        if set(clf.classes_) != set(CLASSES):
            raise ValueError(f"Classes inattendues pour le modele {name}")
        p_correct = clf.predict_proba(X_correct)
        p_wrong = clf.predict_proba(X_wrong)
        tv = 0.5 * np.abs(p_correct - p_wrong).sum(axis=1)
        if np.any((tv < -1e-6) | (tv > 1 + 1e-6)):
            raise ValueError("Distance TV hors de [0,1]")
        pred_c = clf.classes_[p_correct.argmax(axis=1)]
        pred_w = clf.classes_[p_wrong.argmax(axis=1)]
        wrong_label = val["label"].map(
            {c: CLASSES[(i + 1) % len(CLASSES)] for i, c in enumerate(CLASSES)}
        ).to_numpy()
        report["modele"][name] = {
            "tv_moyenne": round(float(tv.mean()), 4),
            "tv_mediane": round(float(np.median(tv)), 4),
            "tv_p90": round(float(np.quantile(tv, 0.90)), 4),
            "flips_bonne_vs_mauvaise": int(np.count_nonzero(pred_c != pred_w)),
            "taux_flips": round(float(np.mean(pred_c != pred_w)), 4),
            "redirections_vers_classe_du_mauvais_carre": int(
                np.count_nonzero((pred_c != wrong_label) & (pred_w == wrong_label))
            ),
        }
        # Contrôle de traçabilité : les CSV et les modèles sauvegardés doivent
        # normalement décrire la même exécution. Ne jamais mélanger leurs scores.
        csv_predictions = root / "outputs" / "dinov2" / f"predictions_{name}_val_{NOM}.csv"
        if csv_predictions.is_file():
            saved = pd.read_csv(csv_predictions)
            if saved["image"].duplicated().any() or set(saved["image"]) != set(image_ids):
                raise ValueError(f"CSV non aligné avec la validation : {csv_predictions}")
            saved = saved.set_index("image").loc[image_ids]
            differences = {
                "couleur_correcte": int(np.count_nonzero(
                    saved["prediction_couleur_correcte"].to_numpy() != pred_c
                )),
                "couleur_incorrecte": int(np.count_nonzero(
                    saved["prediction_couleur_incorrecte"].to_numpy() != pred_w
                )),
            }
            report["modele"][name]["discordances_avec_csv_predictions"] = differences
        per_image[f"score_tv_{name}"] = tv
        per_image[f"flip_{name}"] = pred_c != pred_w
        scores[name] = tv

    seuil = float(np.quantile(scores["propre"], 0.95))
    report["seuil_exploratoire"] = {
        "calibration": "95e percentile du score TV du modele propre sur la validation",
        "valeur": round(seuil, 6),
        "remarque": "ce seuil est calibre et evalue sur la meme validation : a verifier sur test independant",
        "taux_de_signalements_validation": {
            name: round(float(np.mean(s > seuil)), 4) for name, s in scores.items()
        },
    }
    per_image["score_exces_biaise_moins_propre"] = scores["biaise"] - scores["propre"]
    per_image = per_image.sort_values("score_exces_biaise_moins_propre", ascending=False)
    out = root / "outputs" / "analysis" if NOM == "full" else root / "outputs" / "analysis" / NOM
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_signal_validation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    per_image.to_csv(out / "audit_signal_par_image.csv", index=False)
    save_histogram(scores, out / "audit_signal_histogramme.png")
    print("\n=== SHORTCUTLENS : SCORE D'AUDIT (VALIDATION) ===")
    print(f"Images={len(val)} ; groupes={val['group_id'].nunique()}")
    for name, entry in report["modele"].items():
        print(f"{name} : TV moyenne={entry['tv_moyenne']:.4f}, flips={entry['flips_bonne_vs_mauvaise']}, "
              f"redirections vers fausse couleur={entry['redirections_vers_classe_du_mauvais_carre']}")
    for name, entry in report["modele"].items():
        differences = entry.get("discordances_avec_csv_predictions", {})
        if any(differences.values()):
            print(f"ATTENTION {name} : prédictions CSV et modèles .joblib divergents "
                  f"({differences}). Ne pas mélanger ces deux sources dans le rapport.")
    print(f"Seuil exploratoire={seuil:.4f} ; part signalee="
          f"{report['seuil_exploratoire']['taux_de_signalements_validation']}")
    print(f"Fichiers crees dans : {out}")
    print("IMPORTANT : ce score mesure une sensibilite experimentale aux couleurs, pas une etiologie clinique.")



# --- Intervalles de confiance du détecteur (lecture seule des scores) ---
def main_ic():
    """IC 95 % (bootstrap par lésion) de l'AUROC / AUPRC de chaque méthode du détecteur,
    et de l'écart d'AUROC entre ShortcutLens (detecteur_combine) et chaque autre méthode.
    Lit outputs/detection/scores_<split>_<nom>.csv : ne modifie AUCUN fichier du détecteur
    (les résultats figés du test final restent intacts)."""
    parser = argparse.ArgumentParser(prog="analyze_shortcuts.py ic")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    scores_path = ROOT / "outputs" / "detection" / f"scores_{args.split}_{NOM}.csv"
    if not scores_path.is_file():
        raise SystemExit(f"Scores absents : {scores_path}\nLancer d'abord le détecteur (menu 4).")
    sc = pd.read_csv(scores_path)
    groups = sc["image"].map(pd.read_csv(ROOT / "data" / "artifact_manifest.csv")
                             .set_index("image")["group_id"]).fillna(sc["image"]).astype(str).to_numpy()
    methodes = {c[len("score_"):]: sc[c].to_numpy() for c in sc.columns if c.startswith("score_")}

    # Référence « couleur » (score TV, connaît la vraie classe) : validation seulement
    ref = OUT_DIR / "audit_signal_par_image.csv"
    if args.split == "val" and ref.is_file():
        tv = sc["image"].map(pd.read_csv(ref).set_index("image")["score_tv_biaise"])
        if tv.notna().all():
            methodes["reference_couleur"] = tv.to_numpy()

    y = sc["raccourci"].to_numpy()
    rng = np.random.default_rng(SEED)
    uniques, inverse = np.unique(groups, return_inverse=True)
    membres = [np.flatnonzero(inverse == g) for g in range(len(uniques))]
    tirages = {m: {"auroc": [], "auprc": []} for m in methodes}
    ecarts = {m: [] for m in methodes if m != "detecteur_combine"}
    for _ in range(BOOTSTRAPS):
        idx = np.concatenate([membres[g] for g in rng.integers(0, len(membres), len(membres))])
        if len(np.unique(y[idx])) < 2:
            continue
        auc = {m: roc_auc_score(y[idx], s[idx]) for m, s in methodes.items()}
        for m, s in methodes.items():
            tirages[m]["auroc"].append(auc[m])
            tirages[m]["auprc"].append(average_precision_score(y[idx], s[idx]))
        if "detecteur_combine" in auc:
            for m in ecarts:
                ecarts[m].append(auc["detecteur_combine"] - auc[m])

    def ic(v):
        return [round(float(x), 4) for x in np.quantile(v, [0.025, 0.975])] if v else None

    resultat = {
        "split": args.split, "classifieur": NOM, "methode": f"bootstrap par lésion, {BOOTSTRAPS} tirages",
        "n_predictions": int(len(y)), "n_raccourcis": int(y.sum()),
        "auroc": {m: round(float(roc_auc_score(y, s)), 4) for m, s in methodes.items()},
        "auroc_ic95": {m: ic(t["auroc"]) for m, t in tirages.items()},
        "auprc_ic95": {m: ic(t["auprc"]) for m, t in tirages.items()},
        "ecart_auroc_shortcutlens_moins_methode_ic95": {m: ic(v) for m, v in ecarts.items()},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"intervalles_confiance_{args.split}.json"
    out.write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n===== INTERVALLES DE CONFIANCE ({args.split}, {NOM}) =====")
    for m in methodes:
        print(f"  {m:20s} AUROC {resultat['auroc'][m]}  IC95 {resultat['auroc_ic95'][m]}")
    print("\nShortcutLens meilleur que chaque méthode ? (écart d'AUROC, IC 95 % ; > 0 = oui)")
    for m, v in resultat["ecart_auroc_shortcutlens_moins_methode_ic95"].items():
        print(f"  vs {m:20s} {v}  -> {'oui' if v and v[0] > 0 else 'non significatif'}")
    if "reference_couleur" in methodes:
        print("  (reference_couleur connaît la vraie classe : c'est une référence, pas un concurrent)")
    print(f"\nRésultats : {out}")


def main():
    """Point d'entrée unifié : overview (défaut), signal ou ic. Option --head commune."""
    global NOM, OUT_DIR
    commun = argparse.ArgumentParser(add_help=False)
    commun.add_argument("--head", choices=["logreg", "mlp", "svm"], default="logreg")
    commun.add_argument("--epochs", type=int, default=160)
    options, reste = commun.parse_known_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *reste]
    NOM = nom_run("full", options.head, options.epochs)
    if NOM != "full":
        OUT_DIR = ROOT / "outputs" / "analysis" / NOM
    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("Usage : python scripts/analyze_shortcuts.py [overview|signal [--root CHEMIN]|ic [--split val|test]]")
        print("Sans argument : analyse des prédictions CSV. Avec signal : audit TV depuis les caches.")
        return
    if len(sys.argv) > 1 and sys.argv[1] == "signal":
        sys.argv.pop(1)
        main_signal()
    elif len(sys.argv) > 1 and sys.argv[1] == "ic":
        sys.argv.pop(1)
        main_ic()
    elif len(sys.argv) == 1 or sys.argv[1] == "overview":
        if len(sys.argv) > 1:
            sys.argv.pop(1)
        main_overview()
    else:
        sys.exit("Usage : python scripts/analyze_shortcuts.py [overview|signal [--root CHEMIN]]")


if __name__ == "__main__":
    main()
