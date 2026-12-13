# Annotation a la main des artefacts naturels (partie 2)
#
# Affiche les images une par une. Dans le terminal, on tape les lettres
# des artefacts qu'on voit, puis Entree :
#   r = regle   e = encre   c = cadre noir   p = poils   b = bulles   s = pastille (sticker)
#   Entree seule = aucun artefact      q = quitter (on peut reprendre plus tard)
#
# Exemple : "e c" puis Entree -> encre + cadre
#
# Mode VERIFICATION : pour relire une annotation deja remplie (par exemple par une IA).
# La reponse actuelle est affichee :
#   Entree = d'accord (on garde)   lettres = on remplace   - = aucun artefact   q = quitter
# Chaque image relue est marquee verifie=1 (colonne ajoutee au fichier).
#
# Utilisation (depuis la racine du projet) :
#   python scripts/annotate.py                    (premier lot : annotation_a_remplir.csv)
#   python scripts/annotate.py extra              (deuxieme lot : annotation_extra.csv)
#   python scripts/annotate.py verifier           (relire le premier lot)
#   python scripts/annotate.py extra verifier     (relire le deuxieme lot)

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_data import photo_path, prepare_image

ARGS = [a for a in sys.argv[1:] if a != "verifier"]
VERIFIER = "verifier" in sys.argv[1:]
NOM = ARGS[0] if ARGS else "a_remplir"
FICHIER = ROOT / "outputs" / "artifacts_naturels" / "annotation" / f"annotation_{NOM}.csv"
TOUCHES = {"r": "regle", "e": "encre", "c": "cadre", "p": "poils", "b": "bulles", "s": "pastille"}


def lettres_actuelles(feuille, i):
    return "".join(l for l, nom in TOUCHES.items() if feuille.loc[i, nom] == "1")


def demander(prompt):
    """Renvoie un ensemble de lettres, "garder", "aucun" ou "q"."""
    while True:
        reponse = input(prompt).strip().lower()
        if reponse == "q":
            return "q"
        if VERIFIER and reponse == "":
            return "garder"
        if reponse in ("-", "0") or (not VERIFIER and reponse == ""):
            return set()
        lettres = set(reponse.replace(" ", "").replace(",", ""))
        inconnues = lettres - set(TOUCHES)
        if inconnues:
            print("lettre inconnue :", "".join(sorted(inconnues)), "-> recommencer")
            continue
        return lettres


def main():
    if not FICHIER.exists():
        sys.exit(f"Fichier introuvable : {FICHIER}")

    feuille = pd.read_csv(FICHIER, dtype=str).fillna("")
    if "verifie" not in feuille.columns:
        feuille["verifie"] = ""
    labels = dict(zip(*pd.read_csv(ROOT / "data" / "artifact_manifest.csv")[["image", "label"]].values.T))
    vides = feuille[list(TOUCHES.values())].eq("").all(axis=1)

    if VERIFIER:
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

        if VERIFIER:
            actuel = lettres_actuelles(feuille, i) or "-"
            reponse = demander(f"n°{feuille.loc[i, 'numero']} [actuel : {actuel}] > ")
        else:
            reponse = demander(f"n°{feuille.loc[i, 'numero']} > ")

        if reponse == "q":
            feuille.to_csv(FICHIER, index=False)
            print("Sauvegarde. Relancer la meme commande pour continuer.")
            break
        if reponse != "garder":
            avant = lettres_actuelles(feuille, i)
            for lettre, nom in TOUCHES.items():
                feuille.loc[i, nom] = "1" if lettre in reponse else "0"
            if VERIFIER and lettres_actuelles(feuille, i) != avant:
                corrigees += 1
        if VERIFIER:
            feuille.loc[i, "verifie"] = "1"
        feuille.to_csv(FICHIER, index=False)   # sauvegarde apres chaque image
    else:
        print("\nFini !", FICHIER)

    plt.close(fig)
    if VERIFIER:
        n = int((feuille["verifie"] == "1").sum())
        print(f"Images verifiees par un humain : {n}/{len(feuille)}   (corrigees pendant cette session : {corrigees})")


if __name__ == "__main__":
    main()
