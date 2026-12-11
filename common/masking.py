"""Masquage contrefactuel  à tout le projet ShortcutLens.

- mask(image, masque)              : efface la zone de l'artefact
- random_mask_like(masque, ...)    : masque de contrôle de même forme et même
                                     taille, placé ailleurs (hors artefact,
                                     hors lésion si on la fournit)

Conventions : image = np.uint8 (H, W, 3) RGB ; masque = np.bool_ (H, W),
True = pixels à masquer.
"""
import cv2
import numpy as np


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


if __name__ == "__main__":
    img = np.full((224, 224, 3), 180, np.uint8)
    cv2.circle(img, (112, 112), 50, (90, 50, 40), -1)
    art = np.zeros((224, 224), bool); art[200:215, 20:200] = True
    img[art] = 0
    les = np.zeros((224, 224), bool); cv2.circle(les.view(np.uint8), (112, 112), 50, 1, -1)
    rnd = random_mask_like(art, lesion=les)
    assert rnd.sum() == art.sum(), "même taille"
    assert not (rnd & les).any(), "hors lésion"
    for mode in ("inpaint", "mean"):
        out = mask(img, art, mode)
        assert out[art].mean() > 100, mode
    print("OK : masque aléatoire de", rnd.sum(), "pixels, hors lésion et hors artefact")
