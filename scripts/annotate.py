# Annotation a la main des artefacts naturels (partie 2)
#
# Affiche les images une par une. Dans le terminal, on tape les lettres
# des artefacts qu'on voit, puis Entree :
#   r = regle   e = encre   c = cadre noir   p = poils   b = bulles   s = pastille (sticker)
#   Entree seule = aucun artefact      q = quitter (on peut reprendre plus tard)
#
# Exemple : "e c" puis Entree -> encre + cadre
#
# Utilisation (depuis la racine du projet) :
#   python scripts/annotate.py            (premier lot : annotation_a_remplir.csv)
#   python scripts/annotate.py extra      (deuxieme lot : annotation_extra.csv)
#
# Le fichier rempli : outputs/artifacts_naturels/annotation/annotation_a_remplir.csv

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_data import photo_path, prepare_image

NOM = sys.argv[1] if len(sys.argv) > 1 else "a_remplir"
FICHIER = ROOT / "outputs" / "artifacts_naturels" / "annotation" / f"annotation_{NOM}.csv"
TOUCHES = {"r": "regle", "e": "encre", "c": "cadre", "p": "poils", "b": "bulles", "s": "pastille"}


def main():
    if not FICHIER.exists():
        sys.exit("Fichier introuvable. Lancer d'abord : python scripts/detect_artifacts.py --pilot 8")

    feuille = pd.read_csv(FICHIER, dtype=str).fillna("")
    labels = dict(zip(*pd.read_csv(ROOT / "data" / "artifact_manifest.csv")[["image", "label"]].values.T))
    a_faire = [i for i in feuille.index if feuille.loc[i, list(TOUCHES.values())].eq("").all()]
    if not a_faire:
        print("Tout est deja annote.")
        return

    print(f"{len(feuille) - len(a_faire)}/{len(feuille)} deja faites, il en reste {len(a_faire)}.")
    print("r=regle  e=encre  c=cadre  p=poils  b=bulles  s=pastille  | Entree=rien  q=quitter\n")

    plt.ion()
    fig, ax = plt.subplots(figsize=(5, 5))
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

        while True:
            reponse = input(f"n°{feuille.loc[i, 'numero']} > ").strip().lower()
            if reponse == "q":
                feuille.to_csv(FICHIER, index=False)
                print("Sauvegarde. Relancer la meme commande pour continuer.")
                return
            lettres = set(reponse.replace(" ", "").replace(",", ""))
            inconnues = lettres - set(TOUCHES)
            if inconnues:
                print("lettre inconnue :", "".join(sorted(inconnues)), "-> recommencer")
                continue
            break

        for lettre, nom in TOUCHES.items():
            feuille.loc[i, nom] = "1" if lettre in lettres else "0"
        feuille.to_csv(FICHIER, index=False)   # sauvegarde apres chaque image

    plt.close(fig)
    print("\nFini ! Toutes les images sont annotees :", FICHIER)


if __name__ == "__main__":
    main()
