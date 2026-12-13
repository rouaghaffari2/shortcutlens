"""ShortcutLens — score d'audit contrefactuel sur embeddings DINOv2 deja extraits.

Usage (depuis la racine du depot) :
    python scripts/audit_signal_shortcutlens.py

Prerequis : scripts/train_dinov2.py deja execute sans --pilot ; fichiers
  data/feature_cache/full_*/val/{correct,wrong}/part_*.npz
  outputs/dinov2/model_{propre,biaise}_full.joblib
  data/artifact_manifest.csv

Le score est la distance en variation totale entre les distributions de
predictions des variantes 'bonne couleur' et 'mauvaise couleur'. La couleur
'correcte' et la couleur 'incorrecte' ont ete construites avec le diagnostic
reel lors de l'experimentation : c'est un audit SUPERVISE HORS LIGNE.
L'indicateur signale une SENSIBILITE aux couleurs, pas une verite terrain
independante de dependance aux artefacts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


MODEL_ID = "facebook/dinov2-small"
CLASSES = ["AK", "BCC", "BKL", "DF", "MEL", "NV", "SCC", "VASC"]


def expected_cache(root):
    injection = (root / "scripts" / "create_artifacts.py").read_bytes()
    manifest = (root / "data" / "artifact_manifest.csv").read_bytes()
    fingerprint = hashlib.sha256(
        injection + manifest + MODEL_ID.encode() + b"nocrop_224_v1"
    ).hexdigest()[:10]
    return root / "data" / "feature_cache" / f"full_{fingerprint}"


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


def get_font(size, bold=False):
    candidates = (
        ["DejaVuSans-Bold.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
        if bold else
        ["DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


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


def main():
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
        model_path = root / "outputs" / "dinov2" / f"model_{name}_full.joblib"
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
    out = root / "outputs" / "analysis"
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
    print(f"Seuil exploratoire={seuil:.4f} ; part signalee="
          f"{report['seuil_exploratoire']['taux_de_signalements_validation']}")
    print(f"Fichiers crees dans : {out}")
    print("IMPORTANT : ce score mesure une sensibilite experimentale aux couleurs, pas une etiologie clinique.")


if __name__ == "__main__":
    main()
