#!/usr/bin/env python3
"""Interface locale de ShortcutLens. Lance les modules sans paramètres CLI.

Usage :
    python shortcutlens.py

Partie 1 (artefacts synthétiques) : choix 1 à 5.
Partie 2 (artefacts naturels)     : choix 7 à 10.
Choix 11 : chaîne complète de vérification (tout, sur la validation, en réutilisant les caches).
Choix 12 : classifieur utilisé par les étapes 3, 4, 5, 10 et 11 (logreg, MLP ou SVM).

Choix 13 : TEST FINAL (une seule fois, après avoir figé tous les choix ; verrouillé).
Choix 14 : rapport d'audit rédigé par un LLM (RAG sur nos résultats) + vérification automatique.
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
NATURELS = ROOT / "outputs" / "artifacts_naturels"

# Classifieur choisi (choix 12) : utilisé pour retrouver les bons fichiers
CLASSIFIEUR = {"head": "logreg", "epochs": 160}


def nom_run():
    """Nom des fichiers du classifieur choisi (même règle que tous les scripts)."""
    sys.path.insert(0, str(SCRIPTS))
    from prepare_data import nom_run as regle
    return regle("full", CLASSIFIEUR["head"], CLASSIFIEUR["epochs"])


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


def lancer(nom, *arguments, env=None):
    """Lance un script ; renvoie True si tout s'est bien passé."""
    fichier = SCRIPTS / f"{nom}.py"
    if not fichier.is_file():
        print(f"Script absent : {fichier}")
        return False
    print(f"\n▶ {nom} {' '.join(arguments)} — lancement avec {sys.executable}\n", flush=True)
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
        ("Intervalles de confiance du détecteur", "analyze_shortcuts", ["ic", *options_head()]),
        ("Partie 2 : détection des artefacts naturels", "artifacts_naturels", ["detect"]),
        ("Partie 2 : réglage des seuils", "artifacts_naturels", ["calibrate"]),
        ("Partie 2 : appliquer les nouveaux seuils", "artifacts_naturels", ["detect"]),
        ("Partie 2 : interventions naturelles", "interventions_naturels", options_head()),
    ]
    # Après le TEST final, les modèles / signaux / résultats VAL de la régression logistique
    # sont figés (empreintes dans outputs/final_protocol.json) : on ne les recalcule plus.
    fige = PROTOCOLE.is_file() and CLASSIFIEUR["head"] == "logreg"
    bilan = []
    for titre, script, arguments in etapes:
        print("\n" + "=" * 58 + f"\n{titre}\n" + "=" * 58)
        if fige and script in ("train_dinov2", "interventions", "detector"):
            print("Étape figée par le TEST final (régression logistique) : non recalculée.")
            bilan.append((titre, "figée"))
            continue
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


def rapport_llm():
    print("\nRapport d'audit LLM (RAG sur nos résultats + vérification de chaque chiffre)")
    print("1. Construire la base de faits (aucun appel au LLM)")
    print("2. Générer le rapport avec Gemini (clé : variable GEMINI_API_KEY)")
    print("3. Générer en mode manuel (sans clé : prompts à copier-coller)")
    print("4. Vérifier le rapport existant")
    print("5. Expérience : hallucinations sans RAG / avec RAG / avec few-shot, deux températures")
    print("6. Même expérience avec Qwen2.5-0.5B en local (modèle du TP, plus petit)")
    print("7. Rapport PDF (résumé écrit par le LLM + sections + figures + vérification)")
    try:
        sous = input("Ton choix [2] : ").strip() or "2"
    except (KeyboardInterrupt, EOFError):
        return
    if sous in ("2", "5", "7") and not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        print("Clé absente. Dans PowerShell, avant de lancer le menu : $env:GEMINI_API_KEY=\"ta_cle\"")
        print("(ne jamais écrire la clé dans un fichier du projet ni la pousser sur GitHub)")
        return
    commandes = {"1": ["faits"], "2": ["generer"], "3": ["generer", "--backend", "manuel"],
                 "4": ["verifier"], "5": ["experience"], "6": ["experience", "--backend", "qwen"],
                 "7": ["pdf"]}
    if sous in commandes:
        lancer("rapport_llm", *commandes[sous])
    else:
        print("Choix invalide.")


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
    ("Partie 2 : artefacts naturels effacés sur TEST", "interventions_naturels",
     ("--final-test",), ROOT / "outputs" / "artifacts_naturels" / "results_naturel_test_full.json"),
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
            print("Test final interrompu. Relance le choix 13 pour reprendre "
                  "les étapes manquantes, sans modifier la validation.")
            return
        if not expected.is_file():
            print(f"Sortie attendue absente : {expected}")
            return
    print("\nTEST FINAL TERMINÉ — tous les fichiers enregistrés dans outputs/.")
    print("Ne change plus les modèles, seuils et paramètres en fonction du test.")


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
    print(" 13. TEST FINAL indépendant (une seule fois, choix figés, régression logistique)")
    print(" 14. Rapport d'audit rédigé par un LLM + vérification automatique")
    print(" 0. Quitter")
    print(" Test final : verrouillé derrière vérification + confirmation.")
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
                if PROTOCOLE.is_file():
                    print("ATTENTION : TEST final déjà figé. Ne pas réentraîner la régression logistique "
                          "(choix 1 du sous-menu) ; MLP / SVM restent possibles pour la validation.")
                lancer("train_dinov2")
        elif choix == "3":
            if not MANIFEST.is_file():
                print("Manifeste absent. Prépare d'abord les données (choix 1).")
            elif PROTOCOLE.is_file() and CLASSIFIEUR["head"] == "logreg":
                print("TEST final déjà figé : ne pas recalculer les interventions de la régression logistique.")
            elif signals().is_file() and not demander("Les interventions de validation existent. Les recalculer ?"):
                print(f"Résultats réutilisables : {signals()}")
            elif demander("Le calcul DINOv2 des interventions peut être long. Lancer ?"):
                # Options définies en interne, l'utilisateur ne saisit aucun argument.
                lancer("interventions", "--batch-size", "8", *options_head())
        elif choix == "4":
            if PROTOCOLE.is_file() and CLASSIFIEUR["head"] == "logreg":
                print("TEST final déjà figé : le détecteur de la régression logistique n'est plus recalculé.")
                print("Pour les intervalles de confiance : choix 5 puis 4.")
            elif not signals().is_file():
                print("Signaux absents : lance d'abord les interventions (choix 3).")
            else:
                lancer("detector", *options_head())
        elif choix == "5":
            print("\n1. Comparaison des prédictions (CSV)")
            print("2. Sensibilité aux couleurs (TV, embeddings en cache)")
            print("3. Les deux analyses")
            print("4. Intervalles de confiance du détecteur (validation)")
            try:
                sous_choix = input("Ton choix [3] : ").strip() or "3"
            except (KeyboardInterrupt, EOFError):
                print("\nAnnulé.")
                continue
            if sous_choix in ("1", "3"):
                lancer("analyze_shortcuts", *options_head())
            if sous_choix in ("2", "3"):
                lancer("analyze_shortcuts", "signal", *options_head())
            if sous_choix == "4":
                lancer("analyze_shortcuts", "ic", *options_head())
            if sous_choix not in ("1", "2", "3", "4"):
                print("Choix invalide.")
        elif choix == "6":
            etat()
        elif choix == "7":
            lancer("artifacts_naturels", "detect")
        elif choix == "8":
            try:
                lot = input("Lot : 1 = premier lot, 2 = lot extra [1] : ").strip() or "1"
                mode = input("Mode : 1 = annoter les images vides, 2 = vérifier (relire) [2] : ").strip() or "2"
            except (KeyboardInterrupt, EOFError):
                continue
            arguments = ([] if lot == "1" else ["extra"]) + (["verifier"] if mode == "2" else [])
            lancer("artifacts_naturels", "annotate", *arguments)
        elif choix == "9":
            lancer("artifacts_naturels", "calibrate")
        elif choix == "10":
            if not (NATURELS / "artifacts_naturels_full.csv").is_file():
                print("Artefacts naturels absents : lance d'abord le choix 7.")
            else:
                lancer("interventions_naturels", *options_head())
        elif choix == "11":
            chaine_complete()
        elif choix == "12":
            changer_classifieur()
        elif choix == "13":
            lancer_test_final()
        elif choix == "14":
            rapport_llm()
        else:
            print("Choix invalide. Entre un chiffre entre 0 et 14.")


if __name__ == "__main__":
    main()
