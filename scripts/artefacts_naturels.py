# Partie 2 : artefacts naturels dans les images ISIC (regles, cadres noirs, poils...)
#
# Un seul fichier, trois sous-commandes :
#
#   detect     trouve les artefacts (methodes simples OpenCV + CLIP) et leurs masques
#              python scripts/artefacts_naturels.py detect
#              python scripts/artefacts_naturels.py detect --annotation-extra 60   (60 images de plus a annoter)
#              python scripts/artefacts_naturels.py detect --no-clip               (sans CLIP)
#
#   annotate   annotation a la main (ou verification d'une annotation existante)
#              python scripts/artefacts_naturels.py annotate                 (premier lot)
#              python scripts/artefacts_naturels.py annotate extra           (deuxieme lot)
#              python scripts/artefacts_naturels.py annotate verifier        (relire le premier lot)
#              python scripts/artefacts_naturels.py annotate extra verifier  (relire le deuxieme lot)
#              touches : r=regle e=encre c=cadre p=poils b=bulles s=pastille, Entree, - = aucun, q = quitter
#
#   calibrate  regle les seuils (source CLIP / simple / les deux) a partir de l'annotation
#              python scripts/artefacts_naturels.py calibrate
#              -> outputs/artifacts_naturels/seuils.json, lu ensuite par "detect"
#              (seuils choisis et evalues sur les memes images : F1 un peu optimistes)
#
# Ordre normal : detect -> annotate -> calibrate -> detect (pour appliquer les seuils)
# Ensuite : python scripts/interventions_naturels.py
#
# Resultats dans outputs/artifacts_naturels/

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_data import photo_path, prepare_image

SEED = 42
OUT = ROOT / "outputs" / "artifacts_naturels"
CLIP_ID = "openai/clip-vit-base-patch32"

# seuils (on pourra les changer apres l'annotation a la main)
SEUIL_NOIR = 35          # un pixel est noir si son niveau de gris < 35
SEUIL_CADRE = 0.03       # cadre si au moins 3% de l'image est noire et touche le bord
SEUIL_ENCRE = 0.004      # encre si au moins 0.4% des pixels sont violets/bleus
NB_LIGNES_REGLE = 3      # regle si au moins 3 longues lignes paralleles
LONGUEUR_LIGNE = 70      # longueur min d'une ligne (image 224x224)
SEUIL_CLIP = 0.6

# phrases pour CLIP : on compare chaque artefact a une image propre
PHRASE_PROPRE = "a dermoscopy image of a skin lesion on clean skin"
PHRASES = {
    "regle": "a dermoscopy image of a skin lesion with a ruler next to it",
    "encre": "a dermoscopy image of a skin lesion with purple ink pen markings",
    "cadre": "a dermoscopy image of a skin lesion inside a black circular frame",
    "poils": "a dermoscopy image of a skin lesion covered by dark hairs",
    "bulles": "a dermoscopy image of a skin lesion with air bubbles",
    "pastille": "a dermoscopy image of a skin lesion with a colored sticker",
}



# calibration
DOSSIER = OUT
TYPES = ["regle", "encre", "cadre", "poils", "bulles", "pastille"]
# mesure continue de la methode simple (seulement pour 3 types)
SIMPLE = {"regle": "regle_nb_lignes", "encre": "encre_frac", "cadre": "cadre_frac"}
MIN_EXEMPLES = 5     # en dessous, pas assez d'exemples pour regler un seuil
MIN_F1 = 0.5         # en dessous, le type est desactive



# annotation
TOUCHES = {"r": "regle", "e": "encre", "c": "cadre", "p": "poils", "b": "bulles", "s": "pastille"}

# ======================================================================
# DETECT : detection des artefacts
# ======================================================================

def cherche_cadre(img):
    gris = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    noir = (gris < SEUIL_NOIR).astype(np.uint8)

    # on garde seulement les zones noires qui touchent le bord de l'image
    _, zones = cv2.connectedComponents(noir)
    bords = np.concatenate([zones[0], zones[-1], zones[:, 0], zones[:, -1]])
    bords = [z for z in np.unique(bords) if z != 0]
    masque = np.isin(zones, bords)

    part = masque.mean()
    return part >= SEUIL_CADRE, masque, part


def cherche_encre(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # violet / bleu bien sature (h va de 0 a 180 dans opencv)
    masque = (h >= 115) & (h <= 165) & (s >= 70) & (v >= 40)
    # enlever les petits points isoles
    masque = cv2.morphologyEx(masque.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    part = masque.mean()
    trouve = part >= SEUIL_ENCRE
    if trouve:
        # on elargit un peu le masque pour bien couvrir le trait
        masque = cv2.dilate(masque, np.ones((5, 5), np.uint8))
    return trouve, masque.astype(bool), part


def cherche_regle(img):
    gris = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    contours = cv2.Canny(gris, 60, 160)
    lignes = cv2.HoughLinesP(contours, 1, np.pi / 180, threshold=50,
                             minLineLength=LONGUEUR_LIGNE, maxLineGap=6)
    masque = np.zeros(gris.shape, np.uint8)
    if lignes is None:
        return False, masque.astype(bool), 0

    lignes = lignes.reshape(-1, 4)
    angles = []
    for x1, y1, x2, y2 in lignes:
        angles.append(np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180)
    angles = np.array(angles)

    # on cherche le plus grand groupe de lignes paralleles (a 10 degres pres)
    def ecart(a, b):
        d = abs(a - b) % 180
        return min(d, 180 - d)

    meilleur = []
    for a in angles:
        groupe = [i for i, b in enumerate(angles) if ecart(a, b) <= 10]
        if len(groupe) > len(meilleur):
            meilleur = groupe

    trouve = len(meilleur) >= NB_LIGNES_REGLE
    # on garde le masque meme si trouve=False : CLIP peut voir la regle a notre place
    if len(meilleur) >= 2:
        for i in meilleur:
            x1, y1, x2, y2 = lignes[i]
            cv2.line(masque, (int(x1), int(y1)), (int(x2), int(y2)), 1, thickness=9)
    return trouve, masque.astype(bool), len(meilleur)


class Clip:
    def __init__(self, batch=16):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.batch = batch
        self.model = CLIPModel.from_pretrained(CLIP_ID).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP_ID)
        self.textes = [PHRASE_PROPRE] + list(PHRASES.values())

    def scores(self, images):
        res = []
        for i in range(0, len(images), self.batch):
            entree = self.proc(text=self.textes, images=images[i:i + self.batch],
                               return_tensors="pt", padding=True)
            with self.torch.inference_mode():
                # similarite image / phrase, deja multipliee par ~100 par CLIP
                sim = self.model(**entree).logits_per_image
            # proba "artefact" contre "propre" pour chaque type
            p = self.torch.sigmoid(sim[:, 1:] - sim[:, :1])
            res.append(p.numpy())
        return np.concatenate(res)


def analyser(df, clip, fichier_cache):
    # si le script a deja tourne, on reprend la ou il s'etait arrete
    deja_fait = {}
    if fichier_cache.exists():
        for r in pd.read_csv(fichier_cache).to_dict("records"):
            deja_fait[r["image"]] = r

    (OUT / "masks").mkdir(parents=True, exist_ok=True)
    a_faire = df[~df["image"].isin(deja_fait)]
    paquet = []

    def traiter_paquet():
        images = [p[1] for p in paquet]
        if clip:
            sc = clip.scores(images)
        else:
            sc = np.full((len(images), len(PHRASES)), np.nan)
        for (nom, _, ligne), s in zip(paquet, sc):
            for k, valeur in zip(PHRASES, s):
                ligne["clip_" + k] = round(float(valeur), 4)
            deja_fait[nom] = ligne
        paquet.clear()
        pd.DataFrame(list(deja_fait.values())).to_csv(fichier_cache, index=False)

    for i, row in enumerate(a_faire.itertuples(index=False)):
        with Image.open(photo_path(row)) as brute:
            img = prepare_image(brute, row.label, add_artifact=False)   # meme 224x224 que la partie 1
        rgb = np.asarray(img)

        cadre, m_cadre, part_cadre = cherche_cadre(rgb)
        encre, m_encre, part_encre = cherche_encre(rgb)
        regle, m_regle, nb_lignes = cherche_regle(rgb)

        # un masque par type (le choix final se fait dans decision())
        for nom, m in [("cadre", m_cadre), ("encre", m_encre), ("regle", m_regle)]:
            if m.any():
                Image.fromarray(m.astype(np.uint8) * 255).save(OUT / "masks" / f"{row.image}_{nom}.png")
        masque = m_cadre | m_regle | (m_encre if encre else False)

        ligne = {
            "image": row.image, "label": row.label, "split": row.split,
            "cadre_simple": int(cadre), "cadre_frac": round(float(part_cadre), 4),
            "encre_simple": int(encre), "encre_frac": round(float(part_encre), 5),
            "regle_simple": int(regle), "regle_nb_lignes": nb_lignes,
            "masque_frac": round(float(masque.mean()), 4),
        }
        paquet.append((row.image, img, ligne))
        if len(paquet) == 32:
            traiter_paquet()

        if (i + 1) % 200 == 0 or i + 1 == len(a_faire):
            print(f"{i + 1}/{len(a_faire)} images", flush=True)

    if paquet:
        traiter_paquet()
    return pd.DataFrame(list(deja_fait.values()))


def lire_seuils():
    fichier = OUT / "seuils.json"
    if fichier.exists():
        return json.loads(fichier.read_text(encoding="utf-8"))["par_type"]
    return None


def masque_type(image, label, k):
    """Masque d'un type (cadre / encre / regle), recalcule s'il n'a pas ete sauvegarde."""
    f = OUT / "masks" / f"{image}_{k}.png"
    if f.exists():
        return np.asarray(Image.open(f)) > 0
    if k not in ("cadre", "encre", "regle"):
        return None
    with Image.open(photo_path(pd.Series({"image": image, "label": label}))) as brute:
        rgb = np.asarray(prepare_image(brute, label, add_artifact=False))
    fonction = {"cadre": cherche_cadre, "encre": cherche_encre, "regle": cherche_regle}[k]
    _, m, _ = fonction(rgb)
    if m.any():
        Image.fromarray(m.astype(np.uint8) * 255).save(f)
        return m
    return None


def decision(res, avec_clip):
    seuils = lire_seuils()
    simple = {"regle": "regle_nb_lignes", "encre": "encre_frac", "cadre": "cadre_frac"}
    if seuils:
        print("seuils regles utilises (seuils.json)")

    types, masques = [], []
    for r in res.to_dict("records"):
        t = []
        if seuils:
            for k, s in seuils.items():
                if s["source"] == "desactive":
                    continue
                vu = False
                if s.get("seuil_clip") is not None and avec_clip and r["clip_" + k] >= s["seuil_clip"]:
                    vu = True
                if s.get("seuil_simple") is not None and r[simple[k]] >= s["seuil_simple"]:
                    vu = True
                if vu:
                    t.append(k)
        else:
            for k in ["cadre", "encre", "regle"]:
                if r[k + "_simple"] == 1:
                    t.append(k)
            if avec_clip:
                for k in PHRASES:
                    if r["clip_" + k] >= SEUIL_CLIP and k not in t:
                        t.append(k)
        t = sorted(t)
        types.append("+".join(t))

        # masque final = union des masques des types trouves (poils : pas de masque)
        union = None
        for k in t:
            m = masque_type(r["image"], r["label"], k)
            if m is not None:
                union = m if union is None else (union | m)
        if union is not None and union.any():
            Image.fromarray(union.astype(np.uint8) * 255).save(OUT / "masks" / f"{r['image']}.png")
            masques.append("masks/" + r["image"] + ".png")
        else:
            masques.append("")

    res = res.copy()
    res["types"] = types
    res["defaut"] = (res["types"] != "").astype(int)
    res["masque"] = masques
    return res


def preparer_annotation(res, df, n=200, nom="a_remplir", hasard=False):
    # premier lot : moitie avec defaut, moitie sans
    # lot "extra" (hasard=True) : images tirees au hasard parmi toutes, pas deja annotees
    dossier = OUT / "annotation"
    dossier.mkdir(parents=True, exist_ok=True)
    fichier = dossier / f"annotation_{nom}.csv"
    if fichier.exists():
        print(f"{fichier.name} deja present : on n'y touche pas")
        return 0

    if hasard:
        deja = set()
        for f in dossier.glob("annotation_*.csv"):
            deja |= set(pd.read_csv(f)["image"])
        restantes = res[~res["image"].isin(deja)]
        choix = restantes.sample(min(n, len(restantes)), random_state=SEED + 1).reset_index(drop=True)
    else:
        avec = res[res["defaut"] == 1]
        sans = res[res["defaut"] == 0]
        avec = avec.sample(min(n // 2, len(avec)), random_state=SEED)
        sans = sans.sample(min(n - len(avec), len(sans)), random_state=SEED)
        choix = pd.concat([avec, sans]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    choix["numero"] = range(1, len(choix) + 1)

    feuille = choix[["numero", "image"]].copy()
    for k in ["regle", "encre", "cadre", "poils", "bulles", "pastille"]:
        feuille[k] = ""      # mettre 1 si on voit l'artefact, 0 sinon
    feuille.to_csv(fichier, index=False)

    # planches de 20 images numerotees
    labels = dict(zip(df["image"], df["label"]))
    taille = 160
    for debut in range(0, len(choix), 20):
        planche = Image.new("RGB", (5 * taille, 4 * taille), "white")
        dessin = ImageDraw.Draw(planche)
        for j, r in enumerate(choix.iloc[debut:debut + 20].to_dict("records")):
            row = pd.Series({"image": r["image"], "label": labels[r["image"]]})
            with Image.open(photo_path(row)) as brute:
                im = prepare_image(brute, row.label, add_artifact=False).resize((taille, taille))
            x = (j % 5) * taille
            y = (j // 5) * taille
            planche.paste(im, (x, y))
            dessin.text((x + 4, y + 4), str(r["numero"]), fill="white", stroke_width=2, stroke_fill="black")
        prefixe = "planche_" if nom == "a_remplir" else f"planche_{nom}_"
        planche.save(dossier / f"{prefixe}{debut // 20 + 1:02d}.jpg", quality=90)
    return len(choix)


def main_detect():
    parser = argparse.ArgumentParser(prog="artefacts_naturels.py detect")
    parser.add_argument("--pilot", type=int, default=0)
    parser.add_argument("--no-clip", action="store_true")
    parser.add_argument("--n-annotation", type=int, default=200)
    parser.add_argument("--annotation-extra", type=int, default=0,
                        help="prepare N images de plus, tirees au hasard (annotation_extra.csv)")
    args = parser.parse_args()

    df = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")
    if args.pilot:
        df = df.groupby(["split", "label"], group_keys=False).head(args.pilot)
        print("mode pilote")
    OUT.mkdir(parents=True, exist_ok=True)

    nom = f"pilot{args.pilot}" if args.pilot else "full"
    clip = None if args.no_clip else Clip()
    cache = OUT / f"cache_artifacts_{nom}{'_noclip' if args.no_clip else ''}.csv"

    res = analyser(df, clip, cache)
    res = decision(res, avec_clip=not args.no_clip)
    sortie = OUT / f"artifacts_naturels_{nom}.csv"
    res.to_csv(sortie, index=False)
    if args.annotation_extra:
        n = preparer_annotation(res, df, args.annotation_extra, nom="extra", hasard=True)
    else:
        n = preparer_annotation(res, df, min(args.n_annotation, len(res)))

    print("\n--- Artefacts naturels ---")
    print("images analysees :", len(res))
    print("avec defaut :", res["defaut"].sum(), "| sans defaut :", (res["defaut"] == 0).sum())
    tous = [t for ts in res["types"] for t in ts.split("+") if t]
    if tous:
        print("\npar type :")
        print(pd.Series(tous).value_counts().to_string())
    print("\nresultats :", sortie)
    print("masques :", OUT / "masks")
    if n:
        print(n, "images a verifier dans", OUT / "annotation")

# ======================================================================
# CALIBRATE : reglage des seuils
# ======================================================================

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


def main_calibrate():
    parser = argparse.ArgumentParser(prog="artefacts_naturels.py calibrate")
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
    print("Ensuite : python scripts/artefacts_naturels.py detect   (utilise ces seuils)")

# ======================================================================
# ANNOTATE : annotation / verification a la main
# ======================================================================

def lettres_actuelles(feuille, i):
    return "".join(l for l, nom in TOUCHES.items() if feuille.loc[i, nom] == "1")


def demander_lettres(prompt, verifier):
    """Renvoie un ensemble de lettres, "garder", "aucun" ou "q"."""
    while True:
        reponse = input(prompt).strip().lower()
        if reponse == "q":
            return "q"
        if verifier and reponse == "":
            return "garder"
        if reponse in ("-", "0") or (not verifier and reponse == ""):
            return set()
        lettres = set(reponse.replace(" ", "").replace(",", ""))
        inconnues = lettres - set(TOUCHES)
        if inconnues:
            print("lettre inconnue :", "".join(sorted(inconnues)), "-> recommencer")
            continue
        return lettres


def main_annotate():
    import matplotlib.pyplot as plt
    args = [x for x in sys.argv[1:] if x != "verifier"]
    verifier = "verifier" in sys.argv[1:]
    nom = args[0] if args else "a_remplir"
    fichier = OUT / "annotation" / f"annotation_{nom}.csv"
    if not fichier.exists():
        sys.exit(f"Fichier introuvable : {fichier}")

    feuille = pd.read_csv(fichier, dtype=str).fillna("")
    if "verifie" not in feuille.columns:
        feuille["verifie"] = ""
    labels = dict(zip(*pd.read_csv(ROOT / "data" / "artifact_manifest.csv")[["image", "label"]].values.T))
    vides = feuille[list(TOUCHES.values())].eq("").all(axis=1)

    if verifier:
        a_faire = [i for i in feuille.index if not vides[i] and feuille.loc[i, "verifie"] != "1"]
        print(f"Mode verification : {len(a_faire)} images a relire sur {len(feuille)}.")
        print("Entree = d'accord   lettres = corriger (r e c p b s)   - = aucun   q = quitter\n")
    else:
        a_faire = [i for i in feuille.index if vides[i]]
        print(f"{len(feuille) - len(a_faire)}/{len(feuille)} deja faites, il en reste {len(a_faire)}.")
        print("r=regle  e=encre  c=cadre  p=poils  b=bulles  s=pastille  | Entree=rien  q=quitter\n")
    if not a_faire:
        print("Rien a faire.")
        return

    plt.ion()
    fig, ax = plt.subplots(figsize=(5, 5))
    corrigees = 0
    for i in a_faire:
        image = feuille.loc[i, "image"]
        row = pd.Series({"image": image, "label": labels[image]})
        with Image.open(photo_path(row)) as brute:
            img = prepare_image(brute, row.label, add_artifact=False)
        ax.clear()
        ax.imshow(img)
        ax.set_title(f"n°{feuille.loc[i, 'numero']}  ({image})")
        ax.axis("off")
        fig.canvas.draw()
        plt.pause(0.05)

        if verifier:
            actuel = lettres_actuelles(feuille, i) or "-"
            reponse = demander_lettres(f"n°{feuille.loc[i, 'numero']} [actuel : {actuel}] > ", verifier)
        else:
            reponse = demander_lettres(f"n°{feuille.loc[i, 'numero']} > ", verifier)

        if reponse == "q":
            feuille.to_csv(fichier, index=False)
            print("Sauvegarde. Relancer la meme commande pour continuer.")
            break
        if reponse != "garder":
            avant = lettres_actuelles(feuille, i)
            for lettre, nom in TOUCHES.items():
                feuille.loc[i, nom] = "1" if lettre in reponse else "0"
            if verifier and lettres_actuelles(feuille, i) != avant:
                corrigees += 1
        if verifier:
            feuille.loc[i, "verifie"] = "1"
        feuille.to_csv(fichier, index=False)   # sauvegarde apres chaque image
    else:
        print("\nFini !", fichier)

    plt.close(fig)
    if verifier:
        n = int((feuille["verifie"] == "1").sum())
        print(f"Images verifiees par un humain : {n}/{len(feuille)}   (corrigees pendant cette session : {corrigees})")

def main():
    commandes = {"detect": main_detect, "calibrate": main_calibrate, "annotate": main_annotate}
    if len(sys.argv) < 2 or sys.argv[1] not in commandes:
        print("Usage : python scripts/artefacts_naturels.py [detect|annotate|calibrate] ...")
        print("Voir l'en-tete du fichier pour les options.")
        sys.exit(1)
    commande = sys.argv.pop(1)
    commandes[commande]()


if __name__ == "__main__":
    main()
