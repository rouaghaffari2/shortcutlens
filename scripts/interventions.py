"""ShortcutLens : interventions contrefactuelles sur les artefacts synthétiques.

Pour chaque image du split (val par défaut) et chaque version marquée

  1. image marquée                    -> prédiction, confiance, embedding
  2. carré EFFACÉ (mask)    -> Δprob_art, Δcos_art
  3. zone ALÉATOIRE de même taille    -> Δprob_rand, Δcos_rand   (contrôle)
     effacée hors du carré et hors du centre (où se trouve la lésion)

Vérité terrain (connue grâce à l'image propre, que le détecteur ne voit pas) :
  raccourci = 1 si le modèle prédit la classe de la COULEUR sur l'image
              marquée, alors qu'il ne la prédit pas sur l'image propre.

Utilise les modèles produits par scripts/train_dinov2.py (même --pilot).

À lancer depuis la racine du dépôt :
  python scripts/interventions.py --pilot 8     
  python scripts/interventions.py               
  python scripts/interventions.py --final-test 
"""
import argparse
import os
import sys
from pathlib import Path

import cv2

import joblib
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_data import BOX, COLORS, SIZE, prepare_image, photo_path


# Fonctions de masquage intégrées, initialement dans common/masking.py.
def mask(image: np.ndarray, masque: np.ndarray, mode: str = "inpaint") -> np.ndarray:
    """Retourne une copie de l'image où la zone `masque` est effacée.

    mode = "inpaint" : remplissage par inpainting (Telea), le plus naturel
    mode = "mean"    : remplissage par la couleur moyenne hors masque
    """
    assert image.dtype == np.uint8 and image.ndim == 3
    m = masque.astype(bool)
    if not m.any():
        return image.copy()
    if mode == "inpaint":
        return cv2.inpaint(image, m.astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA)
    if mode == "mean":
        out = image.copy()
        out[m] = image[~m].mean(axis=0).astype(np.uint8)
        return out
    raise ValueError(f"mode inconnu : {mode}")


def random_mask_like(masque: np.ndarray, lesion: np.ndarray | None = None,
                     rng: np.random.Generator | None = None,
                     max_tries: int = 200, max_overlap: float = 0.05) -> np.ndarray:
    """Masque aléatoire de même forme  que `masque`.

    La forme est déplacée à une position tirée au hasard, en évitant
    l'artefact lui-même et la lésion (si `lesion` est fourni). On accepte
    au plus `max_overlap` de recouvrement ; sinon on garde le meilleur essai.
    """
    rng = rng or np.random.default_rng(42)
    m = masque.astype(bool)
    H, W = m.shape
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.zeros_like(m)
    y0, x0 = ys.min(), xs.min()
    h, w = ys.max() - y0 + 1, xs.max() - x0 + 1
    shape = m[y0:y0 + h, x0:x0 + w]
    interdit = m | (lesion.astype(bool) if lesion is not None else False)

    best, best_ov = None, np.inf
    for _ in range(max_tries):
        ny, nx = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
        cand = np.zeros_like(m)
        cand[ny:ny + h, nx:nx + w] = shape
        ov = (cand & interdit).sum() / shape.sum()
        if ov < best_ov:
            best, best_ov = cand, ov
        if ov <= max_overlap:
            break
    return best


MODEL_ID = "facebook/dinov2-small"
CLASSES = list(COLORS)
SEED = 42
CHUNK_SIZE = 128
MARGIN = 2           
LESION_RADIUS = 70  
ART_MASK = np.zeros((SIZE, SIZE), bool)
x0, y0, x1, y1 = BOX
ART_MASK[max(0, y0 - MARGIN):y1 + 1 + MARGIN, max(0, x0 - MARGIN):x1 + 1 + MARGIN] = True
yy, xx = np.mgrid[:SIZE, :SIZE]
LESION_MASK = (yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2 <= LESION_RADIUS ** 2

VERSIONS = ["clean", "marked", "art_masked", "rand_masked"]
def marker_class(label, variant):
    """Classe dont la couleur est dessinée : la vraie (correct) ou la suivante (wrong)."""
    if variant == "correct":
        return label
    return CLASSES[(CLASSES.index(label) + 1) % len(CLASSES)]


def build_images(row, variant, rng):
    """Les 4 versions d'une image : propre, marquée, carré effacé, zone aléatoire effacée."""
    with Image.open(photo_path(row)) as raw:
        clean = prepare_image(raw, row.label, add_artifact=False)
        marked = prepare_image(raw, marker_class(row.label, variant), add_artifact=True)
    arr = np.asarray(marked)
    rand_mask = random_mask_like(ART_MASK, lesion=LESION_MASK, rng=rng)
    return {
        "clean": clean,
        "marked": marked,
        "art_masked": Image.fromarray(mask(arr, ART_MASK, mode="inpaint")),
        "rand_masked": Image.fromarray(mask(arr, rand_mask, mode="inpaint")),
    }


class Dinov2Encoder:
    """Embedding [CLS] DINOv2, mêmes réglages que train_dinov2.py (pas de recadrage)."""

    def __init__(self, batch_size):
        import torch
        from transformers import AutoImageProcessor, AutoModel
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(MODEL_ID, use_fast=False)
        self.model = AutoModel.from_pretrained(MODEL_ID).eval()
        self.batch_size = batch_size

    def __call__(self, images):
        out = []
        for i in range(0, len(images), self.batch_size):
            inputs = self.processor(images=images[i:i + self.batch_size], return_tensors="pt",
                                    do_resize=False, do_center_crop=False)
            with self.torch.inference_mode():
                h = self.model(pixel_values=inputs["pixel_values"]).last_hidden_state[:, 0, :]
            out.append(h.cpu().numpy().astype(np.float32))
        return np.concatenate(out)


def embed_all(frame, variant, encoder, cache_dir):
    """Embeddings des 4 versions, par morceaux en cache (on peut interrompre et relancer)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = {v: [] for v in VERSIONS}
    for start in range(0, len(frame), CHUNK_SIZE):
        part = frame.iloc[start:start + CHUNK_SIZE]
        ids = part["image"].tolist()
        cache = cache_dir / f"{variant}_part_{start:05d}.npz"
        if cache.exists():
            with np.load(cache) as saved:
                if saved["image_ids"].tolist() != ids:
                    raise ValueError(f"Cache incompatible : {cache} (supprimer ce fichier)")
                emb = {v: saved[v] for v in VERSIONS}
        else:
            imgs = {v: [] for v in VERSIONS}
            for k, row in enumerate(part.itertuples(index=False)):
                # graine propre à chaque image : masque aléatoire reproductible
                rng = np.random.default_rng([SEED, start + k, variant == "wrong"])
                for v, im in build_images(row, variant, rng).items():
                    imgs[v].append(im)
            emb = {v: encoder(imgs[v]) for v in VERSIONS}
            np.savez_compressed(cache, image_ids=np.array(ids), **emb)
        for v in VERSIONS:
            parts[v].append(emb[v])
        print(f"{variant} : {min(start + CHUNK_SIZE, len(frame))}/{len(frame)}", flush=True)
    return {v: np.concatenate(parts[v]) for v in VERSIONS}


def cosine_distance(A, B):
    num = np.einsum("ij,ij->i", A, B)
    den = np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-12)
    return 1.0 - num / den


def signals_for(frame, variant, E, clf, model_name):
    """Tableau des signaux pour un modèle et une version (correct / wrong)."""
    classes = list(clf.classes_)
    P = {v: clf.predict_proba(E[v]) for v in VERSIONS}
    rows = np.arange(len(frame))
    pred_idx = P["marked"].argmax(1)          # classe prédite sur l'image marquée
    pred = np.array(classes)[pred_idx]
    pred_clean = np.array(classes)[P["clean"].argmax(1)]
    mk = np.array([marker_class(l, variant) for l in frame["label"]])

    return pd.DataFrame({
        "image": frame["image"].to_numpy(),
        "group_id": frame["group_id"].astype(str).to_numpy(),
        "label": frame["label"].to_numpy(),
        "modele": model_name,
        "variante": variant,
        "classe_marqueur": mk,
        "prediction": pred,
        "prediction_propre": pred_clean,
        "prediction_art_efface": np.array(classes)[P["art_masked"].argmax(1)],
        "prediction_rand_efface": np.array(classes)[P["rand_masked"].argmax(1)],
        # Baseline 1 : confiance (probabilité max du softmax)
        "confiance": P["marked"].max(1),
        # Baseline 2 : chute de probabilité de la classe prédite
        "delta_prob_art": P["marked"][rows, pred_idx] - P["art_masked"][rows, pred_idx],
        "delta_prob_rand": P["marked"][rows, pred_idx] - P["rand_masked"][rows, pred_idx],
        # Baseline 3 : distance cosinus entre embeddings avant / après
        "delta_cos_art": cosine_distance(E["marked"], E["art_masked"]),
        "delta_cos_rand": cosine_distance(E["marked"], E["rand_masked"]),
        # Vérité terrain
        "raccourci": ((pred == mk) & (pred_clean != mk)).astype(int),
        "correct": (pred == frame["label"].to_numpy()).astype(int),
    })


def run(df, split, models, encoder, cache_dir):
    frame = df[df["split"] == split].reset_index(drop=True)
    tables = []
    for variant in ("correct", "wrong"):
        E = embed_all(frame, variant, encoder, cache_dir / split)
        for name, clf in models.items():
            tables.append(signals_for(frame, variant, E, clf, name))
    out = pd.concat(tables, ignore_index=True)
    out.insert(0, "split", split)
    return out


def summary(sig):
    g = sig.groupby(["modele", "variante"])
    s = g.agg(n=("image", "size"), accuracy=("correct", "mean"), taux_raccourci=("raccourci", "mean"),
              d_prob_art=("delta_prob_art", "mean"), d_prob_rand=("delta_prob_rand", "mean"),
              d_cos_art=("delta_cos_art", "mean"), d_cos_rand=("delta_cos_rand", "mean"))
    return s.round(4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", type=int, default=0, help="même valeur que pour train_dinov2.py")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--final-test", action="store_true", help="test indépendant, une seule fois à la fin")
    a = p.parse_args()
    if a.pilot and a.final_test:
        p.error("pas de --final-test avec --pilot")
    final_path = ROOT / "outputs" / "interventions" / "signals_test_full.csv"
    if a.final_test and final_path.exists():
        print(f"Interventions TEST déjà enregistrées : {final_path}. Pas de nouveau calcul.")
        return

    # Une commande directe sans paramètres ne doit pas recalculer silencieusement DINOv2.
    if len(sys.argv) == 1:
        target = ROOT / "outputs" / "interventions" / "signals_val_full.csv"
        if target.is_file():
            print(f"Interventions de validation déjà disponibles : {target}")
        if not sys.stdin.isatty():
            print("Exécution non interactive annulée : passe par python shortcutlens.py.")
            return
        try:
            answer = input("Recalculer les interventions sur la validation (calcul potentiellement long) ? [o/N] : ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\nAnnulé.")
            return
        if answer not in ("o", "oui", "y", "yes"):
            print("Aucun calcul lancé.")
            return
    if a.final_test and os.environ.get("SHORTCUTLENS_FINAL_APPROVED") != "1":
        if not sys.stdin.isatty():
            p.error("Évaluation finale verrouillée : confirmation humaine requise.")
        try:
            confirmation = input("Jeu TEST final : taper exactement TEST FINAL pour confirmer : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAnnulé.")
            return
        if confirmation != "TEST FINAL":
            print("Test final non exécuté.")
            return

    df = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")
    if a.pilot:
        df = df.groupby(["split", "label"], group_keys=False).head(a.pilot)
        print("ATTENTION : mode pilote, scores non représentatifs !")
    tag = f"pilot{a.pilot}" if a.pilot else "full"
    split = "test" if a.final_test else "val"
    if a.final_test:
        val_groups = set(df.loc[df["split"] == "val", "group_id"].astype(str))
        test_groups = set(df.loc[df["split"] == "test", "group_id"].astype(str))
        train_groups = set(df.loc[df["split"] == "train", "group_id"].astype(str))
        if not test_groups or not test_groups.isdisjoint(train_groups | val_groups):
            raise ValueError("Jeu TEST absent ou partageant des lésions avec TRAIN/VAL.")

    model_dir = ROOT / "outputs" / "dinov2"
    models = {}
    for name in ("biaise", "propre"):
        path = model_dir / f"model_{name}_{tag}.joblib"
        if not path.exists():
            sys.exit(f"Modèle introuvable : {path}\nLancer d'abord : python scripts/train_dinov2.py"
                     + (f" --pilot {a.pilot}" if a.pilot else ""))
        models[name] = joblib.load(path)

    print(f"Modèle={MODEL_ID} ; split={split} ; appareil=cpu")
    encoder = Dinov2Encoder(a.batch_size)
    sig = run(df, split, models, encoder, ROOT / "data" / "feature_cache" / f"interventions_{tag}")

    out_dir = ROOT / "outputs" / "interventions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"signals_{split}_{tag}.csv"
    sig.to_csv(out, index=False)

    print("\n===== INTERVENTIONS =====")
    print(summary(sig).to_string())
    print(f"\nSignaux sauvegardés : {out}")
    print("À lire : pour le modèle biaisé, d_prob_art doit être nettement > d_prob_rand.")


if __name__ == "__main__":
    main()