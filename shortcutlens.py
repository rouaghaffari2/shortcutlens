#!/usr/bin/env python3
"""Interface locale de ShortcutLens. Lance les modules sans paramètres CLI.

Usage :
    python shortcutlens.py

Partie 1 (artefacts synthétiques) : choix 1 à 5.
Partie 2 (artefacts naturels)     : choix 7 à 10.
Choix 11 : chaîne complète de vérification (tout, sur la validation, en réutilisant les caches).
Choix 12 : classifieur utilisé par les étapes 3, 4, 5, 10 et 11 (logreg, MLP ou SVM).

Aucune commande TEST n'est proposée ici : le protocole doit d'abord être figé.
"""
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SCRIPTS = ROOT / "scripts"
MANIFEST = ROOT / "data" / "artifact_manifest.csv"
NATURELS = ROOT / "outputs" / "artifacts_naturels"

# Classifieur choisi (choix 12) : utilisé pour retrouver les bons fichiers
CLASSIFIEUR = {"head": "logreg", "epochs": 160}


def nom_run():
    """Même nommage que train_dinov2.py : logreg -> full, mlp -> mlp_e160_full, svm -> svm_full."""
    head = CLASSIFIEUR["head"]
    if head == "mlp":
        return f"mlp_e{CLASSIFIEUR['epochs']}_full"
    if head == "svm":
        return "svm_full"
    return "full"


def options_head():
    return ["--head", CLASSIFIEUR["head"], "--epochs", str(CLASSIFIEUR["epochs"])]


def signals():
    return ROOT / "outputs" / "interventions" / f"signals_val_{nom_run()}.csv"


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
    """Lance un script ; renvoie True si tout s'est bien passé."""
    fichier = SCRIPTS / f"{nom}.py"
    if not fichier.is_file():
        print(f"Script absent : {fichier}")
        return False
    print(f"\n▶ {nom} {' '.join(arguments)} — lancement avec {sys.executable}\n", flush=True)
    try:
        # Même environnement Python (.venv) et même dossier de travail que l'utilisateur.
        resultat = subprocess.run([sys.executable, str(fichier), *arguments], cwd=ROOT, check=False)
    except KeyboardInterrupt:
        print("\nExécution interrompue.")
        return False
    if resultat.returncode:
        print(f"\nÉchec ({resultat.returncode}) : {nom}. Les fichiers existants ont été conservés.")
        return False
    print("\nCommande terminée.")
    return True


def etat():
    nom = nom_run()
    analyse = ROOT / "outputs" / "analysis" if nom == "full" else ROOT / "outputs" / "analysis" / nom
    checks = [
        ("Fichier des données", ROOT / "data" / "dataset.csv"),
        ("Splits", ROOT / "data" / "splits.csv"),
        ("Manifeste", MANIFEST),
        (f"Modèle propre — {CLASSIFIEUR['head']}", ROOT / "outputs" / "dinov2" / f"model_propre_{nom}.joblib"),
        (f"Modèle biaisé — {CLASSIFIEUR['head']}", ROOT / "outputs" / "dinov2" / f"model_biaise_{nom}.joblib"),
        ("Interventions validation", signals()),
        ("Résultats détecteur", ROOT / "outputs" / "detection" / f"results_synthetique_val_{nom}.json"),
        ("Audit validation", analyse / "shortcut_validation.json"),
        ("Signal TV", analyse / "audit_signal_validation.json"),
        ("Partie 2 — artefacts détectés", NATURELS / "artifacts_naturels_full.csv"),
        ("Partie 2 — annotation (lot 1)", NATURELS / "annotation" / "annotation_a_remplir.csv"),
        ("Partie 2 — seuils réglés", NATURELS / "seuils.json"),
        ("Partie 2 — interventions naturelles", NATURELS / f"results_naturel_val_{nom}.json"),
    ]
    print(f"\n--- ÉTAT DES FICHIERS LOCAUX (classifieur : {CLASSIFIEUR['head']}) ---")
    for label, path in checks:
        print(f"{'OK    ' if path.is_file() else 'ABSENT'} {label}")
    print("Présence d'un fichier ≠ validation de son contenu ou de son modèle.")


def chaine_complete():
    """Toute la chaîne sur la VALIDATION, en réutilisant les caches. Aucun test final."""
    print(f"\nChaîne complète de vérification — classifieur : {CLASSIFIEUR['head']}")
    print("Ordre : entraînement (caches) → interventions → analyses → détecteur → partie 2.")
    if not demander("Lancer ? (peut prendre du temps si des caches manquent)", default=True):
        return
    etapes = [
        ("Entraînement (embeddings en cache)", "train_dinov2", [*options_head(), "--cached-only"]),
        ("Interventions (effacer le carré)", "interventions", ["--batch-size", "8", *options_head()]),
        ("Analyse : le modèle triche-t-il ?", "analyze_shortcuts", options_head()),
        ("Analyse : score couleur (TV)", "analyze_shortcuts", ["signal", *options_head()]),
        ("Détecteur ShortcutLens", "detector", options_head()),
        ("Partie 2 : détection des artefacts naturels", "artefacts_naturels", ["detect"]),
        ("Partie 2 : réglage des seuils", "artefacts_naturels", ["calibrate"]),
        ("Partie 2 : appliquer les nouveaux seuils", "artefacts_naturels", ["detect"]),
        ("Partie 2 : interventions naturelles", "interventions_naturels", options_head()),
    ]
    bilan = []
    for titre, script, arguments in etapes:
        print("\n" + "=" * 58 + f"\n{titre}\n" + "=" * 58)
        if arguments == ["calibrate"] and not (NATURELS / "annotation" / "annotation_a_remplir.csv").is_file():
            print("Annotation absente : étape sautée (choix 7 puis 8).")
            bilan.append((titre, "sautée"))
            continue
        ok = lancer(script, *arguments)
        bilan.append((titre, "OK" if ok else "ÉCHEC"))
        if not ok:
            print("Arrêt de la chaîne : corriger l'étape en échec puis relancer.")
            break
    print("\n" + "=" * 58 + "\nBILAN DE LA CHAÎNE\n" + "=" * 58)
    for titre, statut in bilan:
        print(f"{statut:7s} {titre}")
    etat()


def changer_classifieur():
    print("\n1. Régression logistique   2. MLP   3. SVM")
    try:
        choix = input(f"Classifieur [actuel : {CLASSIFIEUR['head']}] : ").strip()
    except (KeyboardInterrupt, EOFError):
        return
    if choix in ("1", "2", "3"):
        CLASSIFIEUR["head"] = {"1": "logreg", "2": "mlp", "3": "svm"}[choix]
        if CLASSIFIEUR["head"] == "mlp":
            try:
                ep = input("Epochs du MLP [160] : ").strip()
                CLASSIFIEUR["epochs"] = int(ep) if ep else 160
            except (ValueError, KeyboardInterrupt, EOFError):
                CLASSIFIEUR["epochs"] = 160
    print(f"Classifieur utilisé : {CLASSIFIEUR['head']} (fichiers « {nom_run()} »)")


def menu():
    print("\n" + "=" * 58)
    print(f" SHORTCUTLENS — MENU PRINCIPAL (VALIDATION) — classifieur : {CLASSIFIEUR['head']}")
    print("=" * 58)
    print(" Partie 1 : artefacts synthétiques")
    print(" 1. Préparer les données")
    print(" 2. Entraîner un classifieur (menu MLP / SVM / logreg)")
    print(" 3. Calculer les interventions")
    print(" 4. Évaluer le détecteur")
    print(" 5. Analyser les raccourcis")
    print(" 6. Vérifier les fichiers disponibles")
    print(" Partie 2 : artefacts naturels (règle, cadre, poils)")
    print(" 7. Détecter les artefacts naturels")
    print(" 8. Annoter / vérifier les images à la main")
    print(" 9. Régler les seuils à partir de l'annotation")
    print(" 10. Interventions sur les artefacts naturels")
    print(" Outils")
    print(" 11. Chaîne complète de vérification (validation)")
    print(" 12. Changer de classifieur")
    print(" 0. Quitter")
    print(" Test final : volontairement absent du menu.")
    try:
        return input("Ton choix : ").strip()
    except (KeyboardInterrupt, EOFError):
        print()
        return "0"


def main():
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
            elif signals().is_file() and not demander("Les interventions de validation existent. Les recalculer ?"):
                print(f"Résultats réutilisables : {signals()}")
            elif demander("Le calcul DINOv2 des interventions peut être long. Lancer ?"):
                # Options définies en interne, l'utilisateur ne saisit aucun argument.
                lancer("interventions", "--batch-size", "8", *options_head())
        elif choix == "4":
            if not signals().is_file():
                print("Signaux absents : lance d'abord les interventions (choix 3).")
            else:
                lancer("detector", *options_head())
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
                lancer("analyze_shortcuts", *options_head())
            if sous_choix in ("2", "3"):
                lancer("analyze_shortcuts", "signal", *options_head())
            if sous_choix not in ("1", "2", "3"):
                print("Choix invalide.")
        elif choix == "6":
            etat()
        elif choix == "7":
            lancer("artefacts_naturels", "detect")
        elif choix == "8":
            try:
                lot = input("Lot : 1 = premier lot, 2 = lot extra [1] : ").strip() or "1"
                mode = input("Mode : 1 = annoter les images vides, 2 = vérifier (relire) [2] : ").strip() or "2"
            except (KeyboardInterrupt, EOFError):
                continue
            arguments = ([] if lot == "1" else ["extra"]) + (["verifier"] if mode == "2" else [])
            lancer("artefacts_naturels", "annotate", *arguments)
        elif choix == "9":
            lancer("artefacts_naturels", "calibrate")
        elif choix == "10":
            if not (NATURELS / "artifacts_naturels_full.csv").is_file():
                print("Artefacts naturels absents : lance d'abord le choix 7.")
            else:
                lancer("interventions_naturels", *options_head())
        elif choix == "11":
            chaine_complete()
        elif choix == "12":
            changer_classifieur()
        else:
            print("Choix invalide. Entre un chiffre entre 0 et 12.")


if __name__ == "__main__":
    main()
