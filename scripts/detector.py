"""ShortcutLens : détecteur de raccourcis + baselines + métriques (piste synthétique).

Lit les signaux de scripts/interventions.py et répond à la question :
« cette prédiction du modèle s'appuie-t-elle sur le carré (raccourci) ? »

Méthodes comparées (score élevé = raccourci suspecté) :
  baseline_softmax    1 - confiance du modèle (classifieur sans audit)
  signal_prediction   Δprob quand on efface le carré
  signal_latent       Δcos  quand on efface le carré
  controle_aleatoire  Δprob quand on efface une zone ALÉATOIRE de même taille
  detecteur_combine   régression logistique sur tous les signaux (ShortcutLens)
                      (Δprob, Δcos, et « la réponse change-t-elle ? » pour le carré et la zone aléatoire)
  reference_couleur   (si présent) score TV de analyze_shortcuts.py signal : change la COULEUR
                      du carré, donc connaît la vraie classe -> référence, pas un détecteur

Protocole :
  - mode validation (par défaut) : validation croisée en 5 plis sur le split val,
    groupés par lésion (les photos d'une même lésion restent dans le même pli).
    Le seuil du F1 est choisi sur les plis d'entraînement, jamais sur le pli évalué.
  - mode --final-test : détecteur et seuils appris sur TOUT le val, évalués une
    seule fois sur le test (lancer d'abord interventions.py --final-test).

Sorties (outputs/detection/) :
  results_synthetique_<split>_<tag>.json   format commun vérifié dans ce script
                                           + intervalles de confiance (bootstrap par lésion)
  scores_<split>_<tag>.csv                 score de chaque méthode, ligne par ligne
  courbes_<split>_<tag>.png                courbes ROC et précision-rappel

À lancer depuis la racine du dépôt :
  python scripts/detector.py --pilot 8
  python scripts/detector.py
  python scripts/detector.py --final-test
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Schéma de résultats intégré (ex-common/results_schema.py).
SCHEMA = {
    "meta": {
        "piste": str,            
        "date": str,
        "seed": int,
        "n_images": {"train": int, "val": int, "test": int},
        "artefacts": list,      
    },
    "classification": {          
        "accuracy": float,
        "accuracy_avec_raccourci": float,
        "accuracy_sans_raccourci": float,
    },
    "detection": {               
        "*": {"auroc": float, "auprc": float, "f1": float, "seuil": float},
    },
    "interventions": {          
        "delta_prob_artefact": float,
        "delta_prob_aleatoire": float,
        "delta_cos_artefact": float,
        "delta_cos_aleatoire": float,
    },
}

METHODES = ["baseline_softmax", "signal_prediction", "signal_latent",
            "controle_aleatoire", "detecteur_combine"]


def _check(obj, schema, path=""):
    errs = []
    if isinstance(schema, dict):
        if not isinstance(obj, dict):
            return [f"{path or 'racine'} : dict attendu"]
        if "*" in schema:
            for k, v in obj.items():
                errs += _check(v, schema["*"], f"{path}.{k}")
            return errs
        for k, sub in schema.items():
            if k not in obj:
                errs.append(f"{path}.{k} manquant")
            else:
                errs += _check(obj[k], sub, f"{path}.{k}")
        return errs
    ok = (obj is None or isinstance(obj, (int, float))) if schema is float else isinstance(obj, schema)
    return [] if ok else [f"{path} : {schema.__name__} attendu, reçu {type(obj).__name__}"]


def validate(results: dict) -> list[str]:
    errs = _check(results, SCHEMA)
    for m in METHODES:
        if m not in results.get("detection", {}):
            errs.append(f".detection.{m} manquant")
    return errs



SEED = 42
MODEL = "biaise"   # le modèle audité ; « propre » sert de témoin
FEATURES = ["confiance", "delta_prob_art", "delta_cos_art", "delta_prob_rand", "delta_cos_rand",
            "diff_prob", "diff_cos", "change_art", "change_rand", "diff_change"]
BOOTSTRAPS = 1000


def add_features(sig):
    sig = sig.copy()
    # ce qui compte : l'effet de l'artefact AU-DELÀ de l'effet d'un masquage quelconque
    sig["diff_prob"] = sig["delta_prob_art"] - sig["delta_prob_rand"]
    sig["diff_cos"] = sig["delta_cos_art"] - sig["delta_cos_rand"]
    # la réponse du modèle change-t-elle quand on efface ? (n'utilise pas la vraie classe)
    sig["change_art"] = (sig["prediction"] != sig["prediction_art_efface"]).astype(int)
    sig["change_rand"] = (sig["prediction"] != sig["prediction_rand_efface"]).astype(int)
    sig["diff_change"] = sig["change_art"] - sig["change_rand"]
    return sig


# --- chaque méthode : (données d'apprentissage, données évaluées) -> scores évalués
def simple(column, sign=1.0):
    def method(train, test):
        return sign * train[column].to_numpy(), sign * test[column].to_numpy()
    return method


def combined(train, test):
    if train["raccourci"].nunique() < 2:   # aucun raccourci à apprendre (mode pilote)
        return np.zeros(len(train)), np.zeros(len(test))
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced",
                                                             random_state=SEED))
    clf.fit(train[FEATURES], train["raccourci"])
    return clf.predict_proba(train[FEATURES])[:, 1], clf.predict_proba(test[FEATURES])[:, 1]


METHODS = {
    "baseline_softmax": lambda tr, te: (1 - tr["confiance"].to_numpy(), 1 - te["confiance"].to_numpy()),
    "signal_prediction": simple("delta_prob_art"),
    "signal_latent": simple("delta_cos_art"),
    "controle_aleatoire": simple("delta_prob_rand"),
    "detecteur_combine": combined,
}
assert list(METHODS) == METHODES


def best_threshold(y, s):
    """Seuil qui maximise le F1 sur les données d'apprentissage."""
    if y.sum() == 0:
        return float(np.max(s)) + 1e-9
    p, r, t = precision_recall_curve(y, s)
    f1 = 2 * p * r / np.maximum(p + r, 1e-12)
    return float(t[np.argmax(f1[:-1])])


def evaluate(y, s, thr):
    if len(np.unique(y)) < 2:   # pas de positifs ou pas de négatifs : métrique indéfinie
        auroc = auprc = None
    else:
        auroc, auprc = float(roc_auc_score(y, s)), float(average_precision_score(y, s))
    return {"auroc": round(auroc, 4) if auroc is not None else None, "auprc": round(auprc, 4) if auprc is not None else None,
            "f1": round(float(f1_score(y, s >= thr, zero_division=0)), 4), "seuil": round(thr, 6)}


def cross_validated(val):
    """Scores hors-pli sur le val ; seuil appris sur les plis d'entraînement."""
    y, groups = val["raccourci"].to_numpy(), val["group_id"].astype(str).to_numpy()
    n_pos = int(y.sum())
    k = min(5, n_pos, len(y) - n_pos, len(np.unique(groups)))
    if k < 2:
        raise ValueError("Pas assez de lésions/étiquettes pour une validation croisée. "
                         "Augmenter la taille du jeu de validation.")
    folds = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED).split(val, y, groups)
    scores = {m: np.zeros(len(val)) for m in METHODS}
    preds = {m: np.zeros(len(val), bool) for m in METHODS}
    seuils = {m: [] for m in METHODS}
    for tr_idx, te_idx in folds:
        tr, te = val.iloc[tr_idx], val.iloc[te_idx]
        for m, f in METHODS.items():
            s_tr, s_te = f(tr, te)
            thr = best_threshold(tr["raccourci"].to_numpy(), s_tr)
            scores[m][te_idx] = s_te
            preds[m][te_idx] = s_te >= thr
            seuils[m].append(thr)
    out = {}
    for m in METHODS:
        s = scores[m]
        r = evaluate(y, s, np.inf)
        r["f1"] = round(float(f1_score(y, preds[m], zero_division=0)), 4)
        r["seuil"] = round(float(np.median(seuils[m])), 6)   # médiane des seuils des plis
        out[m] = r
    return out, scores


def final_test(val, test):
    out, scores = {}, {}
    for m, f in METHODS.items():
        s_val, s_test = f(val, test)
        thr = best_threshold(val["raccourci"].to_numpy(), s_val)
        out[m] = evaluate(test["raccourci"].to_numpy(), s_test, thr)
        scores[m] = s_test
    return out, scores


def bootstrap(y, scores, groups):
    """IC 95 % de l'AUROC et de l'AUPRC en tirant des LÉSIONS entières (group_id) au hasard,
    + IC de l'écart d'AUROC entre ShortcutLens et chaque autre méthode (mêmes tirages)."""
    rng = np.random.default_rng(SEED)
    uniques, inverse = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inverse == g) for g in range(len(uniques))]
    tirages = {m: {"auroc": [], "auprc": []} for m in scores}
    ecarts = {m: [] for m in scores if m != "detecteur_combine"}
    for _ in range(BOOTSTRAPS):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        auc = {}
        for m, s in scores.items():
            auc[m] = roc_auc_score(yb, s[idx])
            tirages[m]["auroc"].append(auc[m])
            tirages[m]["auprc"].append(average_precision_score(yb, s[idx]))
        for m in ecarts:
            ecarts[m].append(auc["detecteur_combine"] - auc[m])

    def ic(values):
        if not values:
            return None
        lo, hi = np.quantile(values, [0.025, 0.975])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "methode": f"bootstrap par lésion (group_id), {BOOTSTRAPS} tirages",
        "auroc_ic95": {m: ic(t["auroc"]) for m, t in tirages.items()},
        "auprc_ic95": {m: ic(t["auprc"]) for m, t in tirages.items()},
        "ecart_auroc_shortcutlens_moins_methode_ic95": {m: ic(v) for m, v in ecarts.items()},
    }


def sans_nan(obj):
    """NaN n'est pas du JSON valide : on le remplace par null."""
    if isinstance(obj, dict):
        return {k: sans_nan(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sans_nan(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def plot(df, scores, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    y = df["raccourci"].to_numpy()
    if len(np.unique(y)) < 2:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for m, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        p, r, _ = precision_recall_curve(y, s)
        ax[0].plot(fpr, tpr, label=f"{m} ({roc_auc_score(y, s):.2f})")
        ax[1].plot(r, p, label=f"{m} ({average_precision_score(y, s):.2f})")
    ax[0].plot([0, 1], [0, 1], ":", color="grey")
    ax[1].axhline(y.mean(), ls=":", color="grey")
    ax[0].set(title="ROC (AUROC)", xlabel="faux positifs", ylabel="vrais positifs")
    ax[1].set(title="Précision-rappel (AUPRC)", xlabel="rappel", ylabel="précision")
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path



def nom_run(tag, head, epochs):
    """Même nommage que train_dinov2.py : logreg -> full, mlp -> mlp_e160_full, svm -> svm_full."""
    if head == "mlp":
        return f"mlp_e{epochs}_{tag}"
    if head == "svm":
        return f"svm_{tag}"
    return tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--head", choices=["logreg", "mlp", "svm"], default="logreg")
    ap.add_argument("--epochs", type=int, default=160)
    a = ap.parse_args()
    if a.final_test:
        if not sys.stdin.isatty():
            ap.error("Évaluation finale verrouillée : confirmation humaine requise.")
        try:
            confirmation = input("Jeu TEST final : taper exactement TEST FINAL pour confirmer : ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nAnnulé.")
            return
        if confirmation != "TEST FINAL":
            print("Test final non exécuté.")
            return
    tag = f"pilot{a.pilot}" if a.pilot else "full"
    nom = nom_run(tag, a.head, a.epochs)
    sig_dir = ROOT / "outputs" / "interventions"

    def load(split):
        path = sig_dir / f"signals_{split}_{nom}.csv"
        if not path.exists():
            sys.exit(f"Introuvable : {path}\nLancer d'abord : python scripts/interventions.py"
                     + (f" --head {a.head}" if a.head != "logreg" else "") + (" --final-test" if split == "test" else ""))
        sig = pd.read_csv(path)
        # Plusieurs images peuvent représenter la même lésion : éviter la fuite de groupe.
        if "group_id" not in sig.columns:
            manifest_groups = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")[["image", "group_id"]]
            sig = sig.merge(manifest_groups, on="image", how="left", validate="many_to_one")
        if sig["group_id"].isna().any():
            raise ValueError("Identifiants group_id introuvables dans le manifeste.")
        return add_features(sig)

    val_all = load("val")
    val = val_all[val_all["modele"] == MODEL].reset_index(drop=True)

    # Référence : score « couleur » (analyze_shortcuts.py signal), s'il a été calculé
    ref_dir = ROOT / "outputs" / "analysis" if nom == "full" else ROOT / "outputs" / "analysis" / nom
    ref_path = ref_dir / "audit_signal_par_image.csv"
    if ref_path.is_file() and not a.final_test:
        ref = pd.read_csv(ref_path).set_index("image")["score_tv_biaise"]
        val["score_couleur"] = val["image"].map(ref)
        if val["score_couleur"].notna().all():
            METHODS["reference_couleur"] = simple("score_couleur")
            print(f"Référence ajoutée : {ref_path.name} (score couleur, connaît la vraie classe)")
    if a.final_test:
        test_all = load("test")
        evald_all = test_all
        evald = test_all[test_all["modele"] == MODEL].reset_index(drop=True)
        detection, scores = final_test(val, evald)
        split = "test"
    else:
        evald_all, evald = val_all, val
        detection, scores = cross_validated(val)
        split = "val"

    # --- classification : accuracy globale et par groupe (avec / sans raccourci)
    y = evald["raccourci"]
    classification = {
        "accuracy": round(float(evald["correct"].mean()), 4),
        "accuracy_avec_raccourci": round(float(evald.loc[y == 1, "correct"].mean()), 4) if y.any() else None,
        "accuracy_sans_raccourci": round(float(evald.loc[y == 0, "correct"].mean()), 4),
    }
    inter = {k: round(float(evald[c].mean()), 4) for k, c in [
        ("delta_prob_artefact", "delta_prob_art"), ("delta_prob_aleatoire", "delta_prob_rand"),
        ("delta_cos_artefact", "delta_cos_art"), ("delta_cos_aleatoire", "delta_cos_rand")]}

    manifest = pd.read_csv(ROOT / "data" / "artifact_manifest.csv")
    if a.pilot:
        manifest = manifest.groupby(["split", "label"], group_keys=False).head(a.pilot)
    print(f"Intervalles de confiance ({BOOTSTRAPS} tirages)...", flush=True)
    ic = bootstrap(evald["raccourci"].to_numpy(), scores, evald["group_id"].astype(str).to_numpy())
    results = {
        "meta": {"piste": "synthetique", "date": date.today().isoformat(), "seed": SEED,
                 "n_images": {s: int((manifest["split"] == s).sum()) for s in ("train", "val", "test")},
                 "artefacts": ["carre_couleur"],
                 "modele_audite": MODEL, "classifieur": a.head, "split_evalue": split, "mode": nom,
                 "n_predictions_evaluees": int(len(evald)), "n_raccourcis": int(y.sum())},
        "classification": classification,
        "detection": detection,
        "intervalles_confiance": ic,
        "interventions": inter,
        "temoin_modele_propre": {
            "taux_raccourci": round(float(evald_all.loc[evald_all.modele == "propre", "raccourci"].mean()), 4),
            "taux_raccourci_modele_biaise": round(float(y.mean()), 4)},
    }
    errs = validate(results)
    if errs:
        print("ATTENTION format :", errs)

    out_dir = ROOT / "outputs" / "detection"
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / f"results_synthetique_{split}_{nom}.json"
    jpath.write_text(json.dumps(sans_nan(results), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    sc = evald[["image", "variante", "label", "prediction", "raccourci"]].copy()
    for m, s in scores.items():
        sc[f"score_{m}"] = s
    sc.to_csv(out_dir / f"scores_{split}_{nom}.csv", index=False)
    fig = plot(evald, scores, out_dir / f"courbes_{split}_{nom}.png")

    print(f"\n===== DÉTECTION ({split}, modèle {MODEL}, classifieur {a.head}) =====")
    print(f"Prédictions évaluées : {len(evald)}  |  raccourcis : {int(y.sum())} ({y.mean():.1%})")
    tableau = pd.DataFrame(detection).T
    tableau["auroc_ic95"] = [str(ic["auroc_ic95"][m]) for m in tableau.index]
    print(tableau.to_string())
    print("\nShortcutLens meilleur que chaque méthode ? (écart d'AUROC, IC 95 % ; > 0 partout = oui)")
    for m, v in ic["ecart_auroc_shortcutlens_moins_methode_ic95"].items():
        verdict = "oui" if v and v[0] > 0 else "non significatif"
        print(f"  vs {m:20s} {v}  -> {verdict}")
    print("\nClassification :", classification)
    print("Témoin (modèle propre) :", results["temoin_modele_propre"])
    if y.sum() < 10:
        print("\nATTENTION : très peu de raccourcis, scores peu fiables (mode pilote ?)")
    print(f"\nRésultats : {jpath}")
    if fig:
        print(f"Courbes : {fig}")


if __name__ == "__main__":
    main()