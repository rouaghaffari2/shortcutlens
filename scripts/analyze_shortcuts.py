"""ShortcutLens : audit des raccourcis sur la VALIDATION, sans GPU ni recalcul DINOv2.

Usage depuis la racine du depot :
    python scripts/analyze_shortcuts.py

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

import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
IN_DIR = ROOT / "outputs" / "dinov2"
OUT_DIR = ROOT / "outputs" / "analysis"
CLASSES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]
SEED = 42
BOOTSTRAPS = 1000


def load_predictions():
    files = {
        "propre": IN_DIR / "predictions_propre_val_full.csv",
        "biaise": IN_DIR / "predictions_biaise_val_full.csv",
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


def main():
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


if __name__ == "__main__":
    main()
