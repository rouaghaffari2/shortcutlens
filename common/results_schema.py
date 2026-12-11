import json
import sys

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
    ok = isinstance(obj, (int, float)) if schema is float else isinstance(obj, schema)
    return [] if ok else [f"{path} : {schema.__name__} attendu, reçu {type(obj).__name__}"]


def validate(results: dict) -> list[str]:
    errs = _check(results, SCHEMA)
    for m in METHODES:
        if m not in results.get("detection", {}):
            errs.append(f".detection.{m} manquant")
    return errs


def exemple() -> dict:
    """Résultats FACTICES, pour développer le rapport LLM sans attendre."""
    det = {m: {"auroc": a, "auprc": a - 0.08, "f1": a - 0.12, "seuil": 0.5}
           for m, a in zip(METHODES, [0.62, 0.78, 0.74, 0.51, 0.86])}
    return {
        "meta": {"piste": "synthetique", "date": "2026-12-11", "seed": 42,
                 "n_images": {"train": 5600, "val": 1200, "test": 1200},
                 "artefacts": ["regle", "pastille", "cadre"]},
        "classification": {"accuracy": 0.81, "accuracy_avec_raccourci": 0.93,
                           "accuracy_sans_raccourci": 0.64},
        "detection": det,
        "interventions": {"delta_prob_artefact": 0.31, "delta_prob_aleatoire": 0.04,
                          "delta_cos_artefact": 0.12, "delta_cos_aleatoire": 0.02},
    }


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "exemple":
        r = exemple()
        assert not validate(r)
        json.dump(r, open("results_exemple.json", "w"), indent=2, ensure_ascii=False)
        print("results_exemple.json écrit (valeurs factices)")
    elif len(sys.argv) == 3 and sys.argv[1] == "check":
        errs = validate(json.load(open(sys.argv[2])))
        print("Format OK" if not errs else "\n".join(errs))
        sys.exit(1 if errs else 0)
    else:
        print(__doc__)
