# Partie 2 : est-ce que le modele utilise les VRAIS artefacts (cadre noir, regle) ?
#
# On prend le modele "propre" de train_dinov2.py : il a ete entraine sur les vraies
# images (sans carre de couleur), donc avec leurs vrais artefacts.
# Pour chaque image du split qui a un artefact (avec un masque) :
#   1. image d'origine                  -> prediction, embedding
#   2. artefact EFFACE (mask de interventions.py) -> la prediction change-t-elle ?
#   3. controle : on efface autant de pixels AILLEURS (hors artefact, hors centre)
# Si effacer l'artefact change beaucoup plus que le controle, le modele s'en sert.
#
# On regarde aussi les donnees : l'artefact est-il lie a la classe dans le train ?
#
# Deux verifications de robustesse sont faites automatiquement :
#   - "taille egale" : seulement les images ou le controle efface autant de pixels
#     que l'artefact (rapport >= 0.95), pour qu'une difference de taille n'explique rien
#   - "couleur moyenne" : on efface en remplissant avec la couleur moyenne de la peau
#     au lieu de l'inpainting, pour verifier que le resultat ne depend pas de la methode
#   - "masque transplante" : on prend le masque EXACT de l'artefact (meme forme, meme
#     taille) et on l'efface sur une autre image qui n'a PAS cet artefact. Si le modele
#     change autant d'avis, l'effet venait de la quantite effacee, pas de l'artefact.
#
# Utilisation (depuis la racine du projet), apres artifacts_naturels.py detect :
#   python scripts/interventions_naturels.py               (regression logistique)
#   python scripts/interventions_naturels.py --head mlp
#   python scripts/interventions_naturels.py --final-test  (une seule fois, a la fin)
#
# Sorties : outputs/artifacts_naturels/interventions_<split>_<classifieur>.csv
#           outputs/artifacts_naturels/results_naturel_<split>_<classifieur>.json

import argparse
import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from interventions import Dinov2Encoder, mask
from prepare_data import SIZE, cosine_distance, nom_run, photo_path, prepare_image

SEED = 42
DOSSIER = ROOT / "outputs" / "artifacts_naturels"
TYPES = ["cadre", "regle"]          # les types qui ont un masque (poils : pas de masque)
CARRE = 16                          # taille des petits carres du masque de controle
BOOTSTRAPS = 1000

yy, xx = np.mgrid[:SIZE, :SIZE]
CENTRE = (yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2 <= 70 ** 2   # zone de la lesion a eviter


def masque_controle(art, rng):
    """Autant de pixels que l'artefact, en petits carres places au hasard ailleurs."""
    libre = ~(art | CENTRE)
    cible = art.sum()
    m = np.zeros_like(art)
    essais = 0
    while m.sum() < cible and essais < 3000:
        essais += 1
        y, x = rng.integers(0, SIZE - CARRE, 2)
        bloc = (slice(y, y + CARRE), slice(x, x + CARRE))
        if libre[bloc].all() and not m[bloc].any():
            m[bloc] = True
    return m


def versions(row, rng, remplissage="inpaint"):
    """Image d'origine, artefact efface, controle efface. Renvoie aussi la taille du controle."""
    with Image.open(photo_path(row)) as brute:
        img = prepare_image(brute, row.label, add_artifact=False)
    arr = np.asarray(img)
    art = np.asarray(Image.open(DOSSIER / row.masque)) > 0
    ctrl = masque_controle(art, rng)
    return ([img, Image.fromarray(mask(arr, art, mode=remplissage)),
             Image.fromarray(mask(arr, ctrl, mode=remplissage))],
            ctrl.sum() / max(art.sum(), 1), art.mean())


def embeddings(frame, encoder, cache_dir, remplissage="inpaint"):
    """Embeddings des 3 versions, par paquets mis en cache (on peut couper et relancer)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    E = {"origine": [], "art": [], "ctrl": []}
    infos = []
    for debut in range(0, len(frame), 128):
        part = frame.iloc[debut:debut + 128]
        fichier = cache_dir / f"part_{debut:05d}.npz"
        if fichier.exists():
            with np.load(fichier) as f:
                if f["images"].tolist() != part["image"].tolist():
                    sys.exit(f"Cache different : supprimer {cache_dir}")
                for k in E:
                    E[k].append(f[k])
                infos.append(f["infos"])
        else:
            imgs = {k: [] for k in E}
            info = []
            for j, row in enumerate(part.itertuples(index=False)):
                rng = np.random.default_rng([SEED, debut + j])
                (o, a, c), ratio, taille = versions(row, rng, remplissage)
                imgs["origine"].append(o)
                imgs["art"].append(a)
                imgs["ctrl"].append(c)
                info.append([ratio, taille])
            emb = {k: encoder(v) for k, v in imgs.items()}
            np.savez_compressed(fichier, images=part["image"].to_numpy().astype(str),
                                infos=np.array(info), **emb)
            for k in E:
                E[k].append(emb[k])
            infos.append(np.array(info))
        print(f"{min(debut + 128, len(frame))}/{len(frame)} images", flush=True)
    return {k: np.concatenate(v) for k, v in E.items()}, np.concatenate(infos)


def transplanter(frame, receveurs, encoder, cache_dir):
    """Pour chaque image avec artefact (donneuse), on efface SON masque sur une image
    receveuse sans artefact. Renvoie les embeddings de la receveuse avant / apres."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 7)
    choix = receveurs.iloc[rng.integers(0, len(receveurs), len(frame))].reset_index(drop=True)
    E = {"avant": [], "apres": []}
    for debut in range(0, len(frame), 128):
        part = frame.iloc[debut:debut + 128]
        rec = choix.iloc[debut:debut + 128]
        fichier = cache_dir / f"part_{debut:05d}.npz"
        if fichier.exists():
            with np.load(fichier) as f:
                if f["images"].tolist() != part["image"].tolist() or f["receveurs"].tolist() != rec["image"].tolist():
                    sys.exit(f"Cache different : supprimer {cache_dir}")
                E["avant"].append(f["avant"])
                E["apres"].append(f["apres"])
        else:
            avant, apres = [], []
            for donneuse, receveuse in zip(part.itertuples(index=False), rec.itertuples(index=False)):
                with Image.open(photo_path(receveuse)) as brute:
                    img = prepare_image(brute, receveuse.label, add_artifact=False)
                m = np.asarray(Image.open(DOSSIER / donneuse.masque)) > 0
                avant.append(img)
                apres.append(Image.fromarray(mask(np.asarray(img), m)))
            emb = {"avant": encoder(avant), "apres": encoder(apres)}
            np.savez_compressed(fichier, images=part["image"].to_numpy().astype(str),
                                receveurs=rec["image"].to_numpy().astype(str), **emb)
            for k in E:
                E[k].append(emb[k])
        print(f"{min(debut + 128, len(frame))}/{len(frame)} images", flush=True)
    return {k: np.concatenate(v) for k, v in E.items()}, choix["image"].to_numpy()


def ic95(valeurs, groupes, rng, fonction=np.mean):
    """Intervalle de confiance par bootstrap sur les lesions (group_id)."""
    uniques, inv = np.unique(groupes, return_inverse=True)
    membres = [np.flatnonzero(inv == g) for g in range(len(uniques))]
    tirages = []
    for _ in range(BOOTSTRAPS):
        idx = np.concatenate([membres[g] for g in rng.integers(0, len(membres), len(membres))])
        tirages.append(fonction(valeurs[idx]))
    return [round(float(np.quantile(tirages, 0.025)), 4), round(float(np.quantile(tirages, 0.975)), 4)]


def lien_avec_la_classe(df, t):
    """Dans le TRAIN : part d'images avec l'artefact par classe + V de Cramer."""
    from scipy.stats import chi2_contingency
    train = df[df["split"] == "train"]
    a = train["types"].fillna("").str.contains(t)
    table = pd.crosstab(train["label"], a)
    part = a.groupby(train["label"]).mean().round(3).to_dict()
    if min(table.shape) < 2:   # artefact present partout (ou nulle part) : pas de test possible
        return {"part_par_classe": part, "v_cramer": None, "p_valeur": None}
    chi2, p, _, _ = chi2_contingency(table)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    return {"part_par_classe": part, "v_cramer": round(float(v), 3), "p_valeur": float(p)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--head", choices=["logreg", "mlp", "svm"], default="logreg")
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    nom = nom_run("full", args.head, args.epochs)
    split = "test" if args.final_test else "val"
    if args.final_test:
        if args.head != "logreg":
            parser.error("le TEST final est figé sur la régression logistique")
        deja = DOSSIER / f"results_naturel_test_{nom}.json"
        if deja.exists():
            print(f"Partie 2 sur TEST déjà réalisée : {deja}. Pas de nouveau calcul.")
            return
        if os.environ.get("SHORTCUTLENS_FINAL_APPROVED") != "1":
            if not sys.stdin.isatty():
                parser.error("TEST final verrouillé : passer par python shortcutlens.py (choix 13).")
            if input("Jeu TEST final : taper exactement TEST FINAL pour confirmer : ").strip() != "TEST FINAL":
                print("Annulé.")
                return

    res = pd.read_csv(DOSSIER / "artifacts_naturels_full.csv")
    manifest = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")[["image", "group_id"]]
    res = res.merge(manifest, on="image", how="left")
    modele_path = ROOT / "outputs" / "dinov2" / f"model_propre_{nom}.joblib"
    if not modele_path.exists():
        sys.exit(f"Modele introuvable : {modele_path}")
    clf = joblib.load(modele_path)
    classes = np.array(clf.classes_)

    # 1. les donnees : l'artefact est-il lie a la classe ?
    lien = {t: lien_avec_la_classe(res, t) for t in TYPES}

    # 2. interventions sur les images du split qui ont un masque
    frame = res[(res["split"] == split) & res["masque"].fillna("").ne("")].reset_index(drop=True)
    frame["masque"] = frame["masque"].astype(str)
    print(f"{len(frame)} images du {split} avec un artefact masquable (classifieur {args.head})")
    encoder = Dinov2Encoder(args.batch_size)
    E, infos = embeddings(frame, encoder, ROOT / "data" / "feature_cache" / f"naturels_{split}")

    P = {k: clf.predict_proba(v) for k, v in E.items()}
    lignes = np.arange(len(frame))
    pred_i = P["origine"].argmax(1)
    out = frame[["image", "label", "split", "group_id", "types"]].copy()
    out["prediction"] = classes[pred_i]
    out["prediction_art_efface"] = classes[P["art"].argmax(1)]
    out["prediction_ctrl_efface"] = classes[P["ctrl"].argmax(1)]
    out["delta_prob_art"] = P["origine"][lignes, pred_i] - P["art"][lignes, pred_i]
    out["delta_prob_ctrl"] = P["origine"][lignes, pred_i] - P["ctrl"][lignes, pred_i]
    out["delta_cos_art"] = cosine_distance(E["origine"], E["art"])
    out["delta_cos_ctrl"] = cosine_distance(E["origine"], E["ctrl"])
    out["change_art"] = (out["prediction"] != out["prediction_art_efface"]).astype(int)
    out["change_ctrl"] = (out["prediction"] != out["prediction_ctrl_efface"]).astype(int)
    out["correct"] = (out["prediction"] == out["label"]).astype(int)
    out["correct_art_efface"] = (out["prediction_art_efface"] == out["label"]).astype(int)
    out["taille_ctrl_ratio"] = infos[:, 0]
    out["taille_artefact"] = infos[:, 1]

    # verification : meme chose en effacant avec la couleur moyenne (au lieu de l'inpainting)
    print("verification : effacement par couleur moyenne")
    E2, _ = embeddings(frame, encoder, ROOT / "data" / "feature_cache" / f"naturels_{split}_moyenne", "mean")
    P2 = {k: clf.predict_proba(v) for k, v in E2.items()}
    out["delta_prob_art_moy"] = P2["origine"][lignes, pred_i] - P2["art"][lignes, pred_i]
    out["delta_prob_ctrl_moy"] = P2["origine"][lignes, pred_i] - P2["ctrl"][lignes, pred_i]
    out["change_art_moy"] = (classes[P2["art"].argmax(1)] != out["prediction"]).astype(int)
    out["change_ctrl_moy"] = (classes[P2["ctrl"].argmax(1)] != out["prediction"]).astype(int)

    # verification : meme masque efface sur une image SANS artefact (cadre ou regle)
    print("verification : masque transplante sur des images sans artefact")
    receveurs = res[(res["split"] == split)
                    & ~res["types"].fillna("").str.contains("cadre|regle")].reset_index(drop=True)
    E3, ids_receveurs = transplanter(frame, receveurs, encoder,
                                     ROOT / "data" / "feature_cache" / f"naturels_{split}_transplant")
    P3 = {k: clf.predict_proba(v) for k, v in E3.items()}
    pred_rec = P3["avant"].argmax(1)
    out["receveur"] = ids_receveurs
    out["delta_prob_transplant"] = P3["avant"][lignes, pred_rec] - P3["apres"][lignes, pred_rec]
    out["change_transplant"] = (P3["apres"].argmax(1) != pred_rec).astype(int)
    out.to_csv(DOSSIER / f"interventions_{split}_{nom}.csv", index=False)

    # 3. resultats par type d'artefact (+ verifications de robustesse)
    rng = np.random.default_rng(SEED)

    def resume(d, suffixe=""):
        if len(d) < 10:
            return None
        g = d["group_id"].fillna(d["image"]).to_numpy()
        art, ctrl = d["delta_prob_art" + suffixe], d["delta_prob_ctrl" + suffixe]
        ch_art, ch_ctrl = d["change_art" + suffixe], d["change_ctrl" + suffixe]
        r = {
            "n_images": int(len(d)),
            "delta_prob_art": round(float(art.mean()), 4),
            "delta_prob_ctrl": round(float(ctrl.mean()), 4),
            "ecart_prob_ic95": ic95((art - ctrl).to_numpy(), g, rng),
            "taux_changement_art": round(float(ch_art.mean()), 4),
            "taux_changement_ctrl": round(float(ch_ctrl.mean()), 4),
            "ecart_changement_ic95": ic95((ch_art - ch_ctrl).to_numpy().astype(float), g, rng),
            "taille_controle_vs_artefact": round(float(d["taille_ctrl_ratio"].mean()), 3),
        }
        r["verdict"] = "utilise" if r["ecart_prob_ic95"][0] > 0 else "pas de preuve"
        return r

    par_type, robustesse = {}, {}
    for t in TYPES:
        d = out[out["types"].fillna("").str.contains(t)]
        r = resume(d)
        if r is None:
            continue
        r["accuracy_avant"] = round(float(d["correct"].mean()), 4)
        r["accuracy_artefact_efface"] = round(float(d["correct_art_efface"].mean()), 4)
        par_type[t] = r
        g = d["group_id"].fillna(d["image"]).to_numpy()
        transplant = {
            "n_images": int(len(d)),
            "delta_prob_vrai_artefact": round(float(d["delta_prob_art"].mean()), 4),
            "delta_prob_meme_masque_sans_artefact": round(float(d["delta_prob_transplant"].mean()), 4),
            "ecart_prob_ic95": ic95((d["delta_prob_art"] - d["delta_prob_transplant"]).to_numpy(), g, rng),
            "taux_changement_vrai_artefact": round(float(d["change_art"].mean()), 4),
            "taux_changement_meme_masque_sans_artefact": round(float(d["change_transplant"].mean()), 4),
            "ecart_changement_ic95": ic95((d["change_art"] - d["change_transplant"]).to_numpy().astype(float), g, rng),
        }
        transplant["verdict"] = "utilise" if transplant["ecart_prob_ic95"][0] > 0 else "pas de preuve"
        robustesse[t] = {
            "taille_egale": resume(d[d["taille_ctrl_ratio"] >= 0.95]),
            "couleur_moyenne": resume(d, "_moy"),
            "masque_transplante": transplant,
        }

    # accuracy du modele sur les images avec / sans artefact (tout le split, sans intervention)
    acc_groupes = {}
    fichier_pred = ROOT / "outputs" / "dinov2" / f"predictions_propre_{split}_{nom}.csv"
    if fichier_pred.exists():
        p = pd.read_csv(fichier_pred).merge(res[["image", "types"]], on="image")
        ok = p["prediction_propre"] == p["label_reel"]
        for t in TYPES:
            a = p["types"].fillna("").str.contains(t)
            acc_groupes[t] = {"n_avec": int(a.sum()), "accuracy_avec": round(float(ok[a].mean()), 4) if a.any() else None,
                              "n_sans": int((~a).sum()),
                              "accuracy_sans": round(float(ok[~a].mean()), 4) if (~a).any() else None}

    resultat = {"meta": {"piste": "naturel", "split": split, "classifieur": args.head,
                         "modele_audite": "propre (entraine sur les vraies images)",
                         "n_images_avec_masque": int(len(out))},
                "lien_artefact_classe_train": lien,
                "interventions": par_type,
                "robustesse": robustesse,
                "accuracy_avec_sans_artefact": acc_groupes,
                "note": "controle = meme nombre de pixels efface ailleurs (hors artefact et hors centre)"}
    chemin = DOSSIER / f"results_naturel_{split}_{nom}.json"
    chemin.write_text(json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n--- Lien artefact / classe dans le train ---")
    for t, l in lien.items():
        print(f"{t:6s} V de Cramer = {l['v_cramer']}  part par classe : {l['part_par_classe']}")
    print("\n--- Effacer l'artefact vs effacer ailleurs (controle) ---")
    for t, r in par_type.items():
        print(f"{t} ({r['n_images']} images) :")
        print(f"   delta prob  artefact {r['delta_prob_art']}  controle {r['delta_prob_ctrl']}"
              f"  ecart IC95 {r['ecart_prob_ic95']}")
        print(f"   prediction change : artefact {r['taux_changement_art']:.1%}  controle {r['taux_changement_ctrl']:.1%}"
              f"  ecart IC95 {r['ecart_changement_ic95']}")
        print(f"   accuracy : avant {r['accuracy_avant']}  artefact efface {r['accuracy_artefact_efface']}"
              f"  (taille controle / artefact : {r['taille_controle_vs_artefact']})")
        verdict = "le modele UTILISE cet artefact" if r["ecart_prob_ic95"][0] > 0 else "pas de preuve d'utilisation"
        print(f"   -> {verdict}")
        tr = robustesse[t]["masque_transplante"]
        print(f"   verification masque_transplante : meme masque sur une image sans {t} :"
              f" delta prob {tr['delta_prob_meme_masque_sans_artefact']} (vrai {t} : {tr['delta_prob_vrai_artefact']}),"
              f" changement {tr['taux_changement_meme_masque_sans_artefact']:.1%} (vrai {t} : {tr['taux_changement_vrai_artefact']:.1%})")
        print(f"      ecart IC95 {tr['ecart_prob_ic95']}  -> {tr['verdict']}")
        for nom_verif, v in robustesse[t].items():
            if nom_verif == "masque_transplante":
                continue
            if v is None:
                print(f"   verification {nom_verif:16s}: trop peu d'images")
            else:
                print(f"   verification {nom_verif:16s}: {v['n_images']} images, ecart IC95 {v['ecart_prob_ic95']}"
                      f"  -> {v['verdict']}")
    if acc_groupes:
        print("\n--- Accuracy du modele avec / sans artefact (sans rien effacer) ---")
        for t, a in acc_groupes.items():
            print(f"{t:6s} avec : {a['accuracy_avec']} ({a['n_avec']} images)   sans : {a['accuracy_sans']} ({a['n_sans']} images)")
    print("\nresultats :", chemin)


if __name__ == "__main__":
    main()
