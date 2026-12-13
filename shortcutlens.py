#!/usr/bin/env python3
"""Interface locale de ShortcutLens. Lance les cinq modules sans paramètres CLI.

Usage :
    python shortcutlens.py

Aucune commande TEST n'est proposée ici : le protocole doit d'abord être figé.
"""
from pathlib import Path
import subprocess
import sys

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


def lancer(nom, *arguments):
    fichier = SCRIPTS / f"{nom}.py"
    if not fichier.is_file():
        print(f"Script absent : {fichier}")
        return
    print(f"\n▶ {nom} — lancement avec {sys.executable}\n", flush=True)
    try:
        # Même environnement Python (.venv) et même dossier de travail que l'utilisateur.
        resultat = subprocess.run([sys.executable, str(fichier), *arguments], cwd=ROOT, check=False)
    except KeyboardInterrupt:
        print("\nExécution interrompue.")
        return
    if resultat.returncode:
        print(f"\nÉchec ({resultat.returncode}) : {nom}. Les fichiers existants ont été conservés.")
    else:
        print("\nCommande terminée.")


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
    print(" 0. Quitter")
    print(" Test final : volontairement absent du menu.")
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
        else:
            print("Choix invalide. Entre un chiffre entre 0 et 6.")


if __name__ == "__main__":
    main()
