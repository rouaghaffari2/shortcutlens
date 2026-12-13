#!/usr/bin/env python3
"""Interface locale de ShortcutLens. Lance les cinq modules sans paramètres CLI.

Usage :
    python shortcutlens.py

Aucune commande TEST n'est proposée ici : le protocole doit d'abord être figé.
"""
from pathlib import Path
import subprocess
import sys
import hashlib
import json
import os
import csv
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
MANIFEST = ROOT / "data" / "artifact_manifest.csv"
SIGNALS = ROOT / "outputs" / "interventions" / "signals_val_full.csv"


def demander(question, default=False):
    choix = "O/n" if default else "o/N"
    while True:
        try:
            reponse = input(f"{question} [{choix}] : ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\nOpération annulée.")
            return False
        if not reponse:
            return default
        if reponse in ("o", "oui", "y", "yes"):
            return True
        if reponse in ("n", "non", "no"):
            return False
        print("Réponds par o ou n.")


def lancer(nom, *arguments, env=None):
    fichier = SCRIPTS / f"{nom}.py"
    if not fichier.is_file():
        print(f"Script absent : {fichier}")
        return False
    print(f"\n▶ {nom} — lancement avec {sys.executable}\n", flush=True)
    try:
        # Même environnement Python (.venv) et même dossier de travail que l'utilisateur.
        resultat = subprocess.run([sys.executable, str(fichier), *arguments],
                                 cwd=ROOT, env=env, check=False)
    except KeyboardInterrupt:
        print("\nExécution interrompue.")
        return False
    if resultat.returncode:
        print(f"\nÉchec ({resultat.returncode}) : {nom}. Les fichiers existants ont été conservés.")
        return False
    else:
        print("\nCommande terminée.")
        return True


def etat():
    checks = [
        ("Fichier des données", ROOT / "data" / "dataset.csv"),
        ("Splits", ROOT / "data" / "splits.csv"),
        ("Manifeste", MANIFEST),
        ("Modèle propre — logreg", ROOT / "outputs" / "dinov2" / "model_propre_full.joblib"),
        ("Modèle biaisé — logreg", ROOT / "outputs" / "dinov2" / "model_biaise_full.joblib"),
        ("Interventions validation", SIGNALS),
        ("Résultats détecteur", ROOT / "outputs" / "detection" / "results_synthetique_val_full.json"),
        ("Audit validation", ROOT / "outputs" / "analysis" / "shortcut_validation.json"),
        ("Signal TV", ROOT / "outputs" / "analysis" / "audit_signal_validation.json"),
    ]
    print("\n--- ÉTAT DES FICHIERS LOCAUX ---")
    for label, path in checks:
        print(f"{'OK    ' if path.is_file() else 'ABSENT'} {label}")
    print("Présence d'un fichier ≠ validation de son contenu ou de son modèle.")



def empreinte(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Les versions exactes des modèles, étiquettes et signaux de validation sont figées
# AVANT la première lecture des images de test.
PROTOCOLE = ROOT / "outputs" / "final_protocol.json"
SOURCES_FIGEES = {
    "manifeste": ROOT / "data" / "artifact_manifest.csv",
    "splits": ROOT / "data" / "splits.csv",
    "modele_propre": ROOT / "outputs" / "dinov2" / "model_propre_full.joblib",
    "modele_biaise": ROOT / "outputs" / "dinov2" / "model_biaise_full.joblib",
    "validation_classif": ROOT / "outputs" / "dinov2" / "results_full_validation.json",
    "signaux_val": ROOT / "outputs" / "interventions" / "signals_val_full.csv",
    "validation_detecteur": ROOT / "outputs" / "detection" / "results_synthetique_val_full.json",
}
ETAPES_TEST = (
    ("Classification sur TEST (sans entraînement)", "train_dinov2",
     ("--evaluate-test-only",), ROOT / "outputs" / "dinov2" / "results_full_test.json"),
    ("Interventions sur TEST", "interventions",
     ("--final-test", "--batch-size", "8"),
     ROOT / "outputs" / "interventions" / "signals_test_full.csv"),
    ("Détecteur entraîné sur VAL et évalué sur TEST", "detector",
     ("--final-test",), ROOT / "outputs" / "detection" / "results_synthetique_test_full.json"),
)


def verifier_protocole():
    manquants = [f"{nom}: {chemin}" for nom, chemin in SOURCES_FIGEES.items()
                 if not chemin.is_file()]
    if manquants:
        raise ValueError("Termine les étapes 1 à 5 avant le TEST. Fichiers absents :\n"
                         + "\n".join(manquants))

    groupes = {"train": set(), "val": set(), "test": set()}
    nombres = {"train": 0, "val": 0, "test": 0}
    images = set()
    with SOURCES_FIGEES["manifeste"].open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            split = row["split"]
            if split not in groupes:
                raise ValueError("Split inconnu dans le manifeste.")
            image = row["image"]
            groupe = row["group_id"]
            if not image or not groupe or image in images:
                raise ValueError("ID image/groupe vide ou image dupliquée dans le manifeste.")
            images.add(image)
            groupes[split].add(groupe)
            nombres[split] += 1
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if groupes[a] & groupes[b]:
            raise ValueError(f"Fuite de lésions entre {a} et {b} : TEST interdit.")
    if any(nombres[s] == 0 for s in nombres):
        raise ValueError("Un split est vide.")
    if nombres["test"] != 848:
        raise ValueError(f"Split TEST inattendu : {nombres['test']} images au lieu de 848.")

    with SOURCES_FIGEES["validation_classif"].open(encoding="utf-8") as f:
        clf_report = json.load(f)
    if clf_report.get("tete", "logreg") != "logreg":
        raise ValueError("Protocole final : classifieur logreg uniquement.")
    with SOURCES_FIGEES["validation_detecteur"].open(encoding="utf-8") as f:
        detector_report = json.load(f)
    if detector_report.get("meta", {}).get("split_evalue") != "val":
        raise ValueError("Le rapport détecteur doit provenir exclusivement de VAL.")
    with SOURCES_FIGEES["signaux_val"].open(newline="", encoding="utf-8") as f:
        count = sum(1 for _ in f) - 1
    if count != 4 * nombres["val"]:
        raise ValueError(f"Signaux VAL incomplets : {count} lignes, attendu {4*nombres['val']}.")

    return {
        "classification": "logreg (propre/biaise), DINOv2 figé",
        "selection": "régression logistique figée avant ouverture du test",
        "detector_fit": "val uniquement ; seuil appris sur val",
        "split_counts": nombres,
        "sha256": {nom: empreinte(path) for nom, path in SOURCES_FIGEES.items()},
    }


def lancer_test_final():
    try:
        actuel = verifier_protocole()
    except (ValueError, KeyError, OSError, json.JSONDecodeError) as e:
        print(f"\nTEST FINAL BLOQUÉ : {e}")
        return

    if PROTOCOLE.is_file():
        try:
            frozen = json.loads(PROTOCOLE.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            print(f"Protocole figé illisible : {e}")
            return
        if frozen.get("sha256") != actuel["sha256"]:
            print("TEST FINAL BLOQUÉ : les modèles, splits ou signaux VAL ont changé "
                  "depuis le gel du protocole. Ne pas relancer sur le test.")
            return

    if not PROTOCOLE.is_file() and any(etape[3].is_file() for etape in ETAPES_TEST):
        print("TEST FINAL BLOQUÉ : des résultats TEST préexistent sans fichier "
              "final_protocol.json. Il faut vérifier leur provenance avant de continuer.")
        return

    restants = [etape for etape in ETAPES_TEST if not etape[3].is_file()]
    if not restants:
        print("\nTest final déjà achevé : aucun nouveau passage sur TEST.")
        print("Résultats : outputs/dinov2/results_full_test.json et "
              "outputs/detection/results_synthetique_test_full.json")
        return

    print("\nTEST FINAL — 848 images indépendantes")
    print("Classifieurs et paramètres FIXÉS. Aucun entraînement sur TEST.")
    print("La première exécution peut recalculer les embeddings des images TEST.")
    if PROTOCOLE.is_file():
        print("Reprise d'une exécution interrompue : seules les étapes manquantes seront exécutées.")
    try:
        confirmation = input('Pour autoriser cet unique test, tape exactement TEST FINAL : ').strip()
    except (KeyboardInterrupt, EOFError):
        print("\nOpération annulée.")
        return
    if confirmation != "TEST FINAL":
        print("Test annulé.")
        return
    if not PROTOCOLE.is_file():
        PROTOCOLE.parent.mkdir(parents=True, exist_ok=True)
        snapshot = {**actuel, "created_utc": datetime.now(timezone.utc).isoformat()}
        PROTOCOLE.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Choix et modèles figés dans {PROTOCOLE}")

    env = os.environ.copy()
    env["SHORTCUTLENS_FINAL_APPROVED"] = "1"  # confirmation déjà donnée dans ce menu
    for title, script, args, expected in ETAPES_TEST:
        if expected.is_file():
            print(f"Déjà terminé : {title} — on conserve les résultats.")
            continue
        print(f"\n--- {title} ---")
        if not lancer(script, *args, env=env):
            print("Test final interrompu. Relance le choix 7 pour reprendre "
                  "les étapes manquantes, sans modifier la validation.")
            return
        if not expected.is_file():
            print(f"Sortie attendue absente : {expected}")
            return
    print("\nTEST FINAL TERMINÉ — tous les fichiers enregistrés dans outputs/.")
    print("Ne change plus les modèles, seuils et paramètres en fonction du test.")


def menu():
    print("\n" + "=" * 58)
    print(" SHORTCUTLENS — MENU PRINCIPAL (VALIDATION)")
    print("=" * 58)
    print(" 1. Préparer les données")
    print(" 2. Entraîner un classifieur (menu MLP / SVM / logreg)")
    print(" 3. Calculer les interventions")
    print(" 4. Évaluer le détecteur")
    print(" 5. Analyser les raccourcis")
    print(" 6. Vérifier les fichiers disponibles")
    print(" 7. TEST FINAL indépendant (une seule fois, choix figés)")
    print(" 0. Quitter")
    print(" Test final : verrouillé derrière vérification + confirmation.")
    try:
        return input("Ton choix : ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        return "0"


def main():
    if not sys.stdin.isatty():
        # Support d'un menu pilotable en pipe pour tests, sans action par défaut.
        pass
    while True:
        choix = menu()
        if choix == "0":
            print("Au revoir !")
            break
        if choix == "1":
            if MANIFEST.is_file() and not demander(
                "Les données sont déjà préparées. Les régénérer ? "
                "(attention : les caches peuvent devenir incompatibles)"
            ):
                print("Conservation des fichiers existants.")
                continue
            if not (ROOT / "Donnees" / "archive").is_dir():
                print("Images ISIC absentes de Donnees/archive : préparation complète impossible.")
                continue
            lancer("prepare_data", "all")
        elif choix == "2":
            if not MANIFEST.is_file():
                print("Manifeste absent. Prépare d'abord les données (choix 1).")
            else:
                lancer("train_dinov2")
        elif choix == "3":
            if not MANIFEST.is_file():
                print("Manifeste absent. Prépare d'abord les données (choix 1).")
            elif SIGNALS.is_file() and not demander("Les interventions de validation existent. Les recalculer ?"):
                print(f"Résultats réutilisables : {SIGNALS}")
            elif demander("Le calcul DINOv2 des interventions peut être long. Lancer ?"):
                # Options définies en interne, l'utilisateur ne saisit aucun argument.
                lancer("interventions", "--batch-size", "8")
        elif choix == "4":
            if not SIGNALS.is_file():
                print("Signaux absents : lance d'abord les interventions (choix 3).")
            else:
                lancer("detector")
        elif choix == "5":
            print("\n1. Comparaison des prédictions (CSV)")
            print("2. Sensibilité aux couleurs (TV, embeddings en cache)")
            print("3. Les deux analyses")
            try:
                sous_choix = input("Ton choix [3] : ").strip() or "3"
            except (KeyboardInterrupt, EOFError):
                print("\nAnnulé.")
                continue
            if sous_choix in ("1", "3"):
                lancer("analyze_shortcuts")
            if sous_choix in ("2", "3"):
                lancer("analyze_shortcuts", "signal")
            if sous_choix not in ("1", "2", "3"):
                print("Choix invalide.")
        elif choix == "6":
            etat()
        elif choix == "7":
            lancer_test_final()
        else:
            print("Choix invalide. Entre un chiffre entre 0 et 7.")


if __name__ == "__main__":
    main()
