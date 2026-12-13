# Partie 2 : reglage des seuils de detection des artefacts naturels
#
# On compare la detection automatique (detect_artifacts.py) a l'annotation
# faite a la main, et pour chaque type d'artefact on choisit :
#   - la source : CLIP, methode simple (OpenCV), ou les deux (OU)
#   - le seuil qui donne le meilleur F1
# Un type est desactive s'il a trop peu d'exemples ou si aucun reglage
# ne marche (F1 trop bas).
#
# Utilisation (depuis la racine du projet) :
#   python scripts/calibrate_artifacts.py
#
# Entrees : outputs/artifacts_naturels/artifacts_naturels_full.csv (sinon _pilot8.csv)
#           tous les fichiers outputs/artifacts_naturels/annotation/annotation_*.csv
# Sortie  : outputs/artifacts_naturels/seuils.json (lu ensuite par detect_artifacts.py)
#
# Attention : les seuils sont choisis et evalues sur les memes images,
# donc les F1 affiches sont un peu optimistes.

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DOSSIER = ROOT / "outputs" / "artifacts_naturels"

TYPES = ["regle", "encre", "cadre", "poils", "bulles", "pastille"]
# mesure continue de la methode simple (seulement pour 3 types)
SIMPLE = {"regle": "regle_nb_lignes", "encre": "encre_frac", "cadre": "cadre_frac"}
MIN_EXEMPLES = 5     # en dessous, pas assez d'exemples pour regler un seuil
MIN_F1 = 0.5         # en dessous, le type est desactive


def meilleur_seuil(y, score):
    """Seuil qui maximise le F1 (on essaie toutes les valeurs observees)."""
    meilleur = (0.0, None)
    for s in np.unique(score):
        f1 = f1_score(y, score >= s, zero_division=0)
        if f1 > meilleur[0]:
            meilleur = (f1, float(s))
    return meilleur


def meilleur_ou(y, clip, simple):
    """Meilleur couple de seuils quand on combine CLIP OU methode simple."""
    meilleur = (0.0, None, None)
    for s1 in np.unique(clip):
        a = clip >= s1
        for s2 in np.unique(simple):
            f1 = f1_score(y, a | (simple >= s2), zero_division=0)
            if f1 > meilleur[0]:
                meilleur = (f1, float(s1), float(s2))
    return meilleur


def mesures(y, pred):
    return {"precision": round(precision_score(y, pred, zero_division=0), 3),
            "rappel": round(recall_score(y, pred, zero_division=0), 3),
            "f1": round(f1_score(y, pred, zero_division=0), 3)}


def auc(y, s):
    return round(roc_auc_score(y, s), 3) if 0 < y.sum() < len(y) else None


def main():
    parser = argparse.ArgumentParser()
    complet = DOSSIER / "artifacts_naturels_full.csv"
    parser.add_argument("--resultats", default=str(complet if complet.exists() else DOSSIER / "artifacts_naturels_pilot8.csv"))
    args = parser.parse_args()

    res = pd.read_csv(args.resultats)
    morceaux = []
    for f in sorted((DOSSIER / "annotation").glob("annotation_*.csv")):
        a = pd.read_csv(f)
        vides = a[TYPES].isna().any(axis=1).sum()
        print(f"{f.name} : {len(a) - vides} images annotees" + (f" ({vides} vides ignorees)" if vides else ""))
        morceaux.append(a.dropna(subset=TYPES))
    ann = pd.concat(morceaux).drop_duplicates("image")
    d = ann.merge(res, on="image", how="inner")
    print(f"{len(d)} images annotees retrouvees dans {Path(args.resultats).name}\n")

    seuils = {}
    lignes = []
    for t in TYPES:
        y = d[t].astype(int).to_numpy()
        n = int(y.sum())
        clip = d["clip_" + t].to_numpy()
        info = {"n_exemples": n, "auroc_clip": auc(y, clip)}

        choix = []   # (f1, source, seuil_clip, seuil_simple)
        f1, s = meilleur_seuil(y, clip)
        choix.append((f1, "clip", s, None))
        if t in SIMPLE:
            simple = d[SIMPLE[t]].to_numpy()
            info["auroc_simple"] = auc(y, simple)
            f1, s = meilleur_seuil(y, simple)
            choix.append((f1, "simple", None, s))
            f1, s1, s2 = meilleur_ou(y, clip, simple)
            choix.append((f1, "les_deux", s1, s2))

        # en cas d'egalite on prefere la solution la plus simple (ordre de la liste)
        f1, source, s_clip, s_simple = max(choix, key=lambda c: c[0])
        if n < MIN_EXEMPLES or f1 < MIN_F1:
            raison = "trop peu d'exemples" if n < MIN_EXEMPLES else "F1 trop bas"
            info.update({"source": "desactive", "raison": raison, "meilleur_f1": round(f1, 3)})
        else:
            pred = np.zeros(len(y), bool)
            if s_clip is not None:
                pred |= clip >= s_clip
            if s_simple is not None:
                pred |= d[SIMPLE[t]].to_numpy() >= s_simple
            info.update({"source": source, "seuil_clip": s_clip, "seuil_simple": s_simple, **mesures(y, pred)})
        seuils[t] = info
        lignes.append({"type": t, "exemples": n, "auroc_clip": info["auroc_clip"],
                       "auroc_simple": info.get("auroc_simple", ""), "choix": info["source"],
                       "precision": info.get("precision", ""), "rappel": info.get("rappel", ""),
                       "f1": info.get("f1", info.get("meilleur_f1"))})

    # « defaut » = au moins un artefact (types actifs seulement), compare a l'annotation
    actifs = [t for t in TYPES if seuils[t]["source"] != "desactive"]
    vrai = d[actifs].astype(int).sum(axis=1) > 0
    pred = np.zeros(len(d), bool)
    for t in actifs:
        if seuils[t]["seuil_clip"] is not None:
            pred |= d["clip_" + t].to_numpy() >= seuils[t]["seuil_clip"]
        if seuils[t]["seuil_simple"] is not None:
            pred |= d[SIMPLE[t]].to_numpy() >= seuils[t]["seuil_simple"]
    global_ = {"types_actifs": actifs, **mesures(vrai, pred),
               "defauts_annotes": int(vrai.sum()), "defauts_predits": int(pred.sum())}

    sortie = {"n_images_annotees": len(d), "par_type": seuils, "image_avec_defaut": global_,
              "note": "seuils choisis et evalues sur les memes images : F1 un peu optimistes"}
    (DOSSIER / "seuils.json").write_text(json.dumps(sortie, ensure_ascii=False, indent=2), encoding="utf-8")

    print(pd.DataFrame(lignes).to_string(index=False))
    print("\nImage avec au moins un defaut (types actifs) :",
          f"precision {global_['precision']}  rappel {global_['rappel']}  F1 {global_['f1']}")
    print("Types desactives :", [t for t in TYPES if t not in actifs] or "aucun")
    print("\nSeuils enregistres :", DOSSIER / "seuils.json")
    print("Ensuite : python scripts/detect_artifacts.py   (utilise ces seuils)")


if __name__ == "__main__":
    main()
