# Rapport d'audit ShortcutLens ecrit par un LLM, puis verifie automatiquement.
#
# Idees du cours (seance 2 : LLM) utilisees ici :
#   - RAG (contre les hallucinations) : le LLM ne recoit que des FAITS extraits de nos
#     fichiers de resultats ; pour chaque section on retrouve les faits utiles (TF-IDF).
#   - In-context learning : un exemple de paragraphe bien source est mis dans le prompt (few-shot).
#   - Decodage : temperature basse et top-p pour un texte factuel.
#   - Verificateur programmatique (comme les recompenses verifiables du RLVR) : chaque chiffre
#     doit etre suivi de sa source [F123] ; le programme compare au vrai resultat.
#   - Best-of-N : on genere N versions, le verificateur garde la meilleure (sa "recompense").
#   - Auto-correction : les erreurs trouvees sont renvoyees au LLM pour qu'il les corrige.
#
# Sous-commandes (depuis la racine du projet) :
#   python scripts/rapport_llm.py faits                       base de faits (outputs/rapport/faits.md)
#   python scripts/rapport_llm.py generer                     rapport complet + verification
#   python scripts/rapport_llm.py generer --backend manuel    sans cle API : prompts a copier-coller
#   python scripts/rapport_llm.py verifier FICHIER.md         verifier n'importe quel texte
#   python scripts/rapport_llm.py experience                  hallucinations : sans RAG / RAG / RAG + few-shot,
#                                                             a deux temperatures (tableau + figure)
#   python scripts/rapport_llm.py pdf --auteurs "..."         rapport PDF : resume ecrit par le LLM, sections,
#                                                             figures, verification, sources (pip install reportlab)
#
# Backends :
#   gemini  Gemini de Google (cle dans la variable d'environnement GEMINI_API_KEY, jamais dans un fichier)
#           PowerShell :  $env:GEMINI_API_KEY="ta_cle"
#   qwen    Qwen2.5-0.5B-Instruct en local (le modele du TP de la seance 2, sans cle, plus faible)
#   manuel  ecrit les prompts dans outputs/rapport/manuel/ ; on colle les reponses a cote, puis on relance
#
# Sorties : outputs/rapport/

import argparse
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DOSSIER = OUT / "rapport"
MODELE_GEMINI = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODELE_QWEN = "Qwen/Qwen2.5-0.5B-Instruct"

# ======================================================================
# 1. BASE DE FAITS (les "documents" du RAG)
# ======================================================================

# (prefixe, fichier, description courte). Les fichiers absents sont simplement ignores.
SOURCES = [
    ("classif_val_logreg", "dinov2/results_full_validation.json", "classification validation, regression logistique"),
    ("classif_val_mlp", "dinov2/results_mlp_e160_full_validation.json", "classification validation, MLP"),
    ("classif_test_logreg", "dinov2/results_full_test.json", "classification TEST final, regression logistique"),
    ("detect_val_logreg", "detection/results_synthetique_val_full.json", "detecteur ShortcutLens validation, regression logistique"),
    ("detect_val_mlp", "detection/results_synthetique_val_mlp_e160_full.json", "detecteur ShortcutLens validation, MLP"),
    ("detect_test_logreg", "detection/results_synthetique_test_full.json", "detecteur ShortcutLens TEST final, regression logistique"),
    ("ic_val_logreg", "analysis/intervalles_confiance_val.json", "intervalles de confiance du detecteur, validation, logreg"),
    ("ic_test_logreg", "analysis/intervalles_confiance_test.json", "intervalles de confiance du detecteur, TEST, logreg"),
    ("ic_val_mlp", "analysis/mlp_e160_full/intervalles_confiance_val.json", "intervalles de confiance du detecteur, validation, MLP"),
    ("triche_val_logreg", "analysis/shortcut_validation.json", "preuve statistique de la triche (couleur du carre), logreg"),
    ("triche_val_mlp", "analysis/mlp_e160_full/shortcut_validation.json", "preuve statistique de la triche (couleur du carre), MLP"),
    ("tv_val_logreg", "analysis/audit_signal_validation.json", "score de sensibilite a la couleur (TV), logreg"),
    ("naturel_val_logreg", "artifacts_naturels/results_naturel_val_full.json", "artefacts naturels (cadre, regle) validation, logreg"),
    ("naturel_val_mlp", "artifacts_naturels/results_naturel_val_mlp_e160_full.json", "artefacts naturels (cadre, regle) validation, MLP"),
    ("naturel_test_logreg", "artifacts_naturels/results_naturel_test_full.json", "artefacts naturels (cadre, regle) TEST, logreg"),
    ("seuils_artefacts", "artifacts_naturels/seuils.json", "reperage des artefacts naturels compare a l'annotation de reference"),
]
# cles sans interet pour le rapport : morceaux de cle exacts, ou textes contenus dans la cle
IGNORER_MORCEAUX = {"mode", "piste", "split_evalue", "classifieur", "chemin", "fichier", "versions",
                    "entrainement_mlp", "seuil", "seuils", "graine", "seed", "date", "created"}
IGNORER_TEXTES = ("matrice", "recall_par_classe")


def a_ignorer(cle):
    return bool(IGNORER_MORCEAUX & set(cle.lower().split("."))) or any(t in cle.lower() for t in IGNORER_TEXTES)

# libelles lisibles des morceaux de cles (pour le LLM et pour l'annexe des sources)
LIBELLES = {
    "propre": "modèle propre", "biaise": "modèle biaisé", "clean": "sans carré",
    "correct": "avec carré de la bonne couleur", "wrong": "avec carré de la mauvaise couleur",
    "classifieurs": "", "balanced_accuracy": "balanced accuracy", "macro_f1": "macro-F1",
    "effet_artefact": "effet du carré :", "detecteur_combine": "détecteur combiné ShortcutLens",
    "baseline_softmax": "baseline 1 (confiance softmax)", "signal_prediction": "baseline 2 (signal prédiction seul)",
    "signal_latent": "baseline 3 (signal latent seul)", "controle_aleatoire": "baseline 4 (contrôle masque aléatoire)",
    "reference_couleur": "référence couleur (score TV)", "auroc_ic95": "IC95 de l'AUROC", "auprc_ic95": "IC95 de l'AUPRC",
    "ecart_auroc_shortcutlens_moins_methode_ic95": "IC95 de l'écart d'AUROC (ShortcutLens moins)",
    "intervalles_confiance": "", "bas": "borne basse", "haut": "borne haute",
    "delta_prob_art": "delta prob en effaçant l'artefact", "delta_prob_ctrl": "delta prob en effaçant ailleurs (contrôle)",
    "ecart_prob_ic95": "IC95 de l'écart de delta prob (artefact moins contrôle)",
    "ecart_changement_ic95": "IC95 de l'écart de taux de changement de prédiction (artefact moins contrôle)",
    "taux_changement_art": "taux de changement de prédiction en effaçant l'artefact",
    "taux_changement_ctrl": "taux de changement de prédiction en effaçant ailleurs (contrôle)",
    "masque_transplante": "contrôle masque transplanté (même masque sur une image sans l'artefact)",
    "taille_egale": "contrôle taille égale", "couleur_moyenne": "contrôle remplissage couleur moyenne",
    "lien_artefact_classe_train": "lien artefact-classe dans le train", "regle": "règle",
    "part_par_classe": "part d'images avec l'artefact, classe", "v_cramer": "V de Cramér",
    "taux_raccourci": "part de raccourcis", "n_raccourcis": "nombre de raccourcis",
    "temoin_modele_propre": "témoin modèle propre", "meta": "", "n_images": "nombre d'images",
    "taille_controle_vs_artefact": "taille du contrôle / taille de l'artefact",
}


def libelle(cle):
    morceaux = [LIBELLES.get(m, m.replace("_", " ")) for m in cle.split(".")]
    return " ".join(m for m in morceaux if m).replace(" :", " :")


def aplatir(objet, chemin=""):
    """Toutes les valeurs d'un JSON, avec leur chemin (les IC [a, b] donnent .bas et .haut)."""
    if isinstance(objet, dict):
        for k, v in objet.items():
            yield from aplatir(v, f"{chemin}.{k}" if chemin else str(k))
    elif isinstance(objet, list) and len(objet) == 2 and all(isinstance(x, (int, float)) for x in objet):
        yield f"{chemin}.bas", objet[0]
        yield f"{chemin}.haut", objet[1]
    elif isinstance(objet, (int, float, str)) and not isinstance(objet, bool):
        yield chemin, objet


def construire_faits():
    faits = []
    for prefixe, fichier, description in SOURCES:
        chemin = OUT / fichier
        if not chemin.is_file():
            continue
        data = json.loads(chemin.read_text(encoding="utf-8-sig"))
        for cle, valeur in aplatir(data):
            if a_ignorer(cle):
                continue
            if isinstance(valeur, float) and not math.isfinite(valeur):
                continue
            if isinstance(valeur, str) and (len(valeur) > 80 or "=" in valeur):   # formules, phrases
                continue
            faits.append({"cle": f"{prefixe}.{cle}", "valeur": valeur,
                          "texte": f"{description} : {libelle(cle)}",
                          "source": f"outputs/{fichier}"})
    for i, f in enumerate(faits, 1):
        f["id"] = f"F{i:03d}"
    return faits


def charger_faits():
    fichier = DOSSIER / "faits.json"
    if not fichier.exists():
        sauver_faits(construire_faits())
    return json.loads(fichier.read_text(encoding="utf-8"))


def sauver_faits(faits):
    DOSSIER.mkdir(parents=True, exist_ok=True)
    (DOSSIER / "faits.json").write_text(json.dumps(faits, ensure_ascii=False, indent=1), encoding="utf-8")
    lignes = ["| id | valeur | description | fichier |", "|---|---|---|---|"]
    lignes += [f"| {f['id']} | {f['valeur']} | {f['texte']} | {f['source']} |" for f in faits]
    (DOSSIER / "faits.md").write_text("\n".join(lignes), encoding="utf-8")


def format_fait(f):
    v = f["valeur"]
    if isinstance(v, float):
        v = f"{v:.4g}" if abs(v) < 1e-3 and v != 0 else round(v, 4)
    return f"[{f['id']}] = {v} -- {f['texte']}"


# ======================================================================
# 2. RECHERCHE DES FAITS UTILES (le "R" du RAG)
# ======================================================================
# Pour chaque section : les fichiers autorises (prefixes), les faits indispensables (regex sur la cle),
# k faits de plus trouves par TF-IDF, et le plan ecrit par nous (sans aucun nombre) : le LLM redige,
# mais c'est nous qui decidons ce qu'il faut dire.

SECTIONS = [
    {"titre": "1. Contexte et protocole",
     "requete": "nombre d'images train validation test, images marquees, groupes de lesions",
     "prefixes": ["classif_val_logreg", "classif_test_logreg", "triche_val_logreg"],
     "obligatoires": [r"classif_val_logreg\.nombre_train$", r"classif_val_logreg\.nombre_train_marquees$",
                      r"classif_val_logreg\.validation\.n_images$", r"classif_test_logreg\.test\.n_images$",
                      r"triche_val_logreg\..*groupe"],
     "k": 4,
     "plan": "Objectif : verifier si un classifieur de lesions s'appuie sur des artefacts visuels plutot que sur "
             "la lesion. Methode : encodeur DINOv2-small fige + tete legere (regression logistique, MLP). "
             "Partie 1 : un petit carre de couleur correle a la classe est ajoute a une partie des images "
             "d'entrainement, ce qui donne une verite terrain ; on compare un modele propre (sans carre) et un "
             "modele biaise (avec carre). Partie 2 : artefacts naturels (cadre noir, regle). Decoupage "
             "entrainement / validation / test par groupe de lesions ; le test final est independant et lance une "
             "seule fois apres avoir fige tous les choix. Donne chaque effectif une seule fois."},
    {"titre": "2. Performance de classification",
     "requete": "balanced accuracy modele propre biaise sans carre bonne couleur mauvaise couleur validation MLP",
     "prefixes": ["classif_"],
     "obligatoires": [r"classif_test_logreg\.test\.classifieurs\.(propre|biaise)\.(clean|correct|wrong)\.balanced_accuracy$",
                      r"classif_val_mlp\.validation\.classifieurs\.biaise\.(correct|wrong)\.balanced_accuracy$"],
     "k": 4,
     "plan": "Concentre-toi sur la balanced accuracy du TEST final (regression logistique). Le modele propre "
             "donne a peu pres le meme score quelle que soit la couleur du carre. Le modele biaise gagne avec la "
             "bonne couleur et perd avec la mauvaise : il utilise le carre. Une phrase pour dire que le MLP en "
             "validation montre la meme tendance. Le niveau absolu reste modeste (huit classes desequilibrees, "
             "tete simple sur des representations figees) : ce n'est pas le but du projet, qui est l'audit."},
    {"titre": "3. Preuve que le modèle biaisé triche",
     "requete": "taux de flips changement de prediction couleur difference de differences intervalle bootstrap score TV",
     "prefixes": ["triche_", "tv_"],
     "obligatoires": [], "k": 14,
     "plan": "Argument central : quand on change seulement la couleur du carre, la prediction du modele biaise "
             "change beaucoup plus souvent que celle du modele propre. L'intervalle de confiance bootstrap (par "
             "groupe de lesions) de la difference exclut zero : c'est une preuve statistique, pas une impression. "
             "Regression logistique d'abord, MLP en une phrase. Termine par le score de sensibilite a la couleur "
             "(TV), qui separe nettement les deux modeles."},
    {"titre": "4. Détection des raccourcis par ShortcutLens",
     "requete": "AUROC AUPRC detecteur combine baselines intervalle de confiance validation part de raccourcis",
     "prefixes": ["detect_", "ic_"],
     "obligatoires": [r"detect_test_logreg\.detection\.[a-z_]+\.auroc$",
                      r"detect_test_logreg\.detection\.detecteur_combine\.(auprc|f1)$",
                      r"detect_test_logreg\.meta\.(n_raccourcis|taux_raccourci)$",
                      r"detect_val_(logreg|mlp)\.detection\.detecteur_combine\.auroc$",
                      r"(detect|ic)_val_(logreg|mlp)\..*auroc_ic95\.detecteur_combine\.(bas|haut)$"],
     "k": 4,
     "plan": "Sur le TEST final, compare l'AUROC du detecteur combine a CHACUNE des quatre baselines, en disant "
             "en une demi-phrase ce que mesure chacune (confiance du softmax ; chute de probabilite quand on "
             "masque l'artefact ; deplacement de la representation DINOv2 ; meme mesure avec un masque aleatoire "
             "de meme taille, qui doit rester au niveau du hasard). Le detecteur combine fait nettement mieux que "
             "la confiance softmax, le signal latent et le controle aleatoire, et un peu mieux que le signal de "
             "prediction seul : dis-le avec cette "
             "nuance. Puis la validation : un intervalle de confiance se donne TOUJOURS avec l'AUROC du MEME "
             "classifieur (regression logistique ou MLP : lis la description de chaque fait). Discute l'AUPRC : bien au-dessus du hasard mais moderee, donc des fausses alertes a un "
             "seuil donne. Les raccourcis restent minoritaires parmi les predictions."},
    {"titre": "5. Artefacts naturels (cadre noir, règle)",
     "requete": "detection artefacts f1 precision rappel V de Cramer effacer artefact controle masque transplante verdict",
     "prefixes": ["naturel_", "seuils_"],
     "obligatoires": [r"seuils_artefacts\.par_type\.(cadre|regle|poils)\.f1$",
                      r"naturel_val_logreg\.lien_artefact_classe_train\.(cadre|regle)\.v_cramer$",
                      r"naturel_val_logreg\.lien_artefact_classe_train\.cadre\.part_par_classe\.(AK|NV)$",
                      r"naturel_test_logreg\.interventions\.(cadre|regle)\.(delta_prob_art|delta_prob_ctrl|verdict|n_images)$",
                      r"naturel_test_logreg\.interventions\.(cadre|regle)\.ecart_prob_ic95\.(bas|haut)$",
                      r"naturel_test_logreg\.robustesse\.(cadre|regle)\.masque_transplante\.(ecart_prob_ic95\.(bas|haut)|verdict)$"],
     "k": 3,
     "plan": "1) Reperage des artefacts (CLIP + regles simples OpenCV, seuils regles sur une annotation) : tres "
             "bon pour le cadre, moyen pour la regle et les poils ; encre et pastilles trop rares, desactivees. "
             "2) Le cadre est fortement lie a la classe dans l'entrainement (frequent chez AK, rare chez NV) : un "
             "raccourci est donc possible. 3) TEST final : effacer l'artefact contre effacer ailleurs. Le "
             "controle simple suggere que la regle est utilisee, mais le controle par masque transplante (meme "
             "forme effacee sur une image sans artefact) montre que l'effet vient de la zone effacee et non de "
             "l'artefact : pas de preuve d'utilisation, ni pour le cadre ni pour la regle. Explique pourquoi ce "
             "controle est le plus juste et que le controle naif aurait donne une fausse alarme."},
    {"titre": "6. Limites et conclusion",
     "requete": "auprc detecteur combine test nombre d'exemples encre pastille regle nombre d'images",
     "prefixes": ["detect_test", "naturel_test", "seuils_"],
     "obligatoires": [r"detect_test_logreg\.detection\.detecteur_combine\.(auroc|auprc)$",
                      r"seuils_artefacts\.par_type\.(encre|pastille)\.n_exemples$",
                      r"naturel_test_logreg\.interventions\.regle\.n_images$"],
     "k": 2,
     "plan": "Limites a discuter : le raccourci de la partie 1 est synthetique et simple ; le detecteur est "
             "valide sur ce raccourci connu, pas encore sur des raccourcis naturels. AUPRC moderee : il faudrait "
             "un seuil adapte a l'usage. Peu d'images avec regle, donc intervalles larges. Les marqueurs (encre, "
             "pastilles) etaient trop rares pour etre etudies. L'annotation de reference des artefacts naturels a "
             "ete faite en grande partie avec l'aide d'un assistant IA, sans validation par un dermatologue : les "
             "seuils et F1 de reperage en dependent. Un seul encodeur (DINOv2-small fige) ; test final seulement "
             "avec la regression logistique. Le verificateur de ce rapport controle les nombres, pas tout le "
             "sens (d'ou une relecture par un second LLM). Conclusion : ce que l'audit permet d'affirmer (le "
             "modele biaise triche, ShortcutLens le detecte bien mieux que les baselines) et ce qu'il ne permet "
             "pas (aucune preuve que le classifieur utilise le cadre ou la regle). Ecris les AUROC et AUPRC en "
             "decimales, pas en pourcentage."},
]


def rechercher(faits, section, k=None):
    """Faits indispensables + les k plus proches de la requete (TF-IDF) parmi les fichiers autorises."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    candidats = [f for f in faits if any(f["cle"].startswith(p) for p in section["prefixes"])]
    if not candidats:
        return []
    choisis = {f["id"] for f in candidats if any(re.search(r, f["cle"]) for r in section["obligatoires"])}
    k = section["k"] if k is None else k
    reste = [f for f in candidats if f["id"] not in choisis]
    if reste and k:
        textes = [f["texte"] for f in reste]
        vec = TfidfVectorizer().fit(textes + [section["requete"]])
        sim = (vec.transform(textes) @ vec.transform([section["requete"]]).T).toarray().ravel()
        choisis |= {reste[i]["id"] for i in np.argsort(-sim)[:k]}
    return sorted([f for f in candidats if f["id"] in choisis], key=lambda f: f["id"])


# ======================================================================
# 3. PROMPTS (consignes + exemple few-shot)
# ======================================================================

SYSTEME = """Tu es un auditeur scientifique en deep learning. Tu rediges, en francais, une section du rapport
d'audit du projet ShortcutLens (detection de raccourcis visuels dans un classifieur de lesions cutanees
ISIC 2019 : DINOv2 fige + tete de classification ; partie 1 : carre de couleur synthetique correle a la
classe ; partie 2 : artefacts naturels comme le cadre noir du dermatoscope et la regle).

REGLES OBLIGATOIRES :
1. Chaque nombre que tu ecris doit venir des FAITS fournis et etre suivi IMMEDIATEMENT de sa source
   entre crochets, par exemple : une AUROC de 0,90 [F012].
2. N'ecris AUCUN nombre absent des faits (pas d'estimation, pas de calcul de tete, pas de nombre invente,
   pas de difference calculee). Si une information manque, ecris qu'elle n'est pas disponible.
3. Tu peux arrondir (2 ou 3 decimales) ou ecrire en pourcentage (0,905 -> 90,5 %), toujours avec la source.
4. Distingue validation et TEST final, et ne presente pas un resultat non significatif comme une preuve.
5. Suis le PLAN donne : choisis les chiffres utiles a l'argument (12 au plus) et dis ce que chacun
   signifie. N'enumere pas tous les faits.
6. Pas de jargon des fichiers (clean, correct, wrong, meta, delta prob art...) : ecris en francais clair.
   Un fait textuel (verdict) se cite sans nombre : « pas de preuve [F349] ».
7. Style : 150 a 300 mots, paragraphes clairs, pas de titre (il est deja ecrit)."""

EXEMPLE_FEW_SHOT = """EXEMPLE (sur d'autres donnees, pour le format) :
FAITS : [X001] = 0.8123 -- detecteur validation : auroc ; [X002] = 0.5012 -- controle aleatoire : auroc ;
[X003] = 0.071 -- part de raccourcis
BON PARAGRAPHE : Le detecteur atteint une AUROC de 0,81 [X001], nettement au-dessus du controle
aleatoire (0,50 [X002]), qui ne fait pas mieux que le hasard : le signal vient bien de l'artefact et non
du simple fait de masquer une zone. Les raccourcis restent rares : 7,1 % [X003] des predictions.
MAUVAIS PARAGRAPHE (interdit) : Le detecteur atteint 0,85 d'AUROC, soit 30 points de plus que le controle.
(0,85 est faux, aucune source n'est donnee, et l'ecart de 30 points est un calcul de tete.)"""


def prompt_section(section, faits_section, few_shot=True, avec_valeurs=True):
    if avec_valeurs:
        liste = "\n".join(format_fait(f) for f in faits_section)
    else:   # condition "sans valeurs" : on donne les sources mais PAS les valeurs
        liste = "\n".join(f"[{f['id']}] = ? -- {f['texte']}" for f in faits_section)
    parties = []
    if few_shot:
        parties.append(EXEMPLE_FEW_SHOT)
    parties.append(f"SECTION A ECRIRE : {section['titre']}")
    parties.append("PLAN (ce qu'il faut dire) : " + section["plan"])
    parties.append("FAITS DISPONIBLES (seule source autorisee) :\n" + liste)
    parties.append("Ecris maintenant le texte de cette section.")
    return "\n\n".join(parties)


def prompt_correction(texte, erreurs, faits_section):
    liste = "\n".join(format_fait(f) for f in faits_section)
    pb = "\n".join(f"- {e}" for e in erreurs)
    return (f"Voici un texte de rapport et les problemes trouves par la verification.\n\n"
            f"TEXTE :\n{texte}\n\nPROBLEMES :\n{pb}\n\nFAITS (seule source autorisee) :\n{liste}\n\n"
            "Reecris le texte en corrigeant UNIQUEMENT ces problemes (valeur, source, sens, ou suppression du "
            "nombre non source). Garde le reste identique. Reponds seulement avec le texte corrige.")


JUGE = """Tu relis un texte de rapport scientifique. On te donne le texte et la liste des faits qu'il cite
(valeur + signification exacte). Les valeurs ont deja ete verifiees : cherche uniquement les ERREURS DE SENS :
- un fait attribue a la mauvaise chose (mauvaise metrique, modele propre/biaise, regression logistique/MLP,
  validation/test, cadre/regle, artefact/controle) ;
- un verdict deforme (ex. « aucun verdict disponible » alors que le fait dit « pas de preuve ») ;
- une conclusion que les faits ne soutiennent pas, ou un resultat non significatif presente comme une preuve ;
- un passage incomprehensible (jargon de fichier, crochets mal formes, phrase sans sens).
Reponds UNIQUEMENT en JSON : {"problemes": [{"phrase": "...", "probleme": "..."}]}  (liste vide si tout va bien)."""


def juger(llm, texte, par_id):
    """Relecture du sens par un second appel au LLM (le verificateur ne controle que les nombres)."""
    cites = sorted(set(re.findall(r"F\d{3,4}", texte)))
    liste = "\n".join(format_fait(par_id[i]) for i in cites if i in par_id)
    reponse = llm(JUGE, f"TEXTE :\n{texte}\n\nFAITS CITES :\n{liste}", 0.0)
    bloc = re.search(r"\{.*\}", reponse or "", re.S)
    try:
        problemes = json.loads(bloc.group(0))["problemes"] if bloc else []
    except (ValueError, KeyError, TypeError):
        return []
    return [f"phrase « {p.get('phrase', '')[:200]} » : {p.get('probleme', '')}" for p in problemes if isinstance(p, dict)]


# ======================================================================
# 4. BACKENDS (appel du LLM)
# ======================================================================

def appel_gemini(systeme, prompt, temperature, top_p=0.9, max_tokens=4096):
    cle = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not cle:
        sys.exit("Cle absente. PowerShell : $env:GEMINI_API_KEY=\"ta_cle\"  (ou --backend manuel / qwen)")
    corps = json.dumps({
        "systemInstruction": {"parts": [{"text": systeme}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature, "topP": top_p, "maxOutputTokens": max_tokens},
    }).encode("utf-8")
    # cles "AQ..." : Vertex AI (mode express) ; cles "AIza..." : Gemini API (AI Studio)
    adresses = [
        f"https://aiplatform.googleapis.com/v1/publishers/google/models/{appel_gemini.modele}:generateContent",
        f"https://generativelanguage.googleapis.com/v1beta/models/{appel_gemini.modele}:generateContent",
    ]
    if cle.startswith("AIza"):
        adresses.reverse()
    derniere = ""
    for adresse in adresses:
        for essai in range(4):
            req = urllib.request.Request(adresse, data=corps, method="POST",
                                         headers={"Content-Type": "application/json", "x-goog-api-key": cle})
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.loads(r.read().decode("utf-8"))
                morceaux = data["candidates"][0]["content"].get("parts", [])
                texte = "".join(p.get("text", "") for p in morceaux if not p.get("thought"))
                if texte.strip():
                    return texte.strip()
                derniere = f"reponse vide ({data['candidates'][0].get('finishReason')})"
                break
            except urllib.error.HTTPError as e:
                message = e.read().decode("utf-8", "ignore")
                derniere = f"HTTP {e.code} : {message[:300]}"
                propose = re.search(r"use models/([\w.-]+)", message)
                if e.code == 404 and propose and propose.group(1) != appel_gemini.modele:
                    # modele retire : Google indique lequel utiliser, on bascule dessus
                    print(f"  (modele {appel_gemini.modele} indisponible, on passe a {propose.group(1)})")
                    appel_gemini.modele = propose.group(1)
                    return appel_gemini(systeme, prompt, temperature, top_p, max_tokens)
                if e.code in (429, 500, 503):          # trop de requetes : on attend et on reessaie
                    time.sleep(5 * (essai + 1))
                    continue
                break                                   # autre erreur : on essaie l'autre adresse
            except (urllib.error.URLError, TimeoutError) as e:
                derniere = f"reseau : {e}"
                time.sleep(3)
    sys.exit(f"Appel Gemini impossible. Derniere erreur : {derniere}")


appel_gemini.modele = MODELE_GEMINI


class Qwen:
    """Modele du TP de la seance 2, en local (petit : utile pour comparer avec un grand modele)."""
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODELE_QWEN)
        self.model = AutoModelForCausalLM.from_pretrained(MODELE_QWEN).eval()

    def __call__(self, systeme, prompt, temperature, top_p=0.9, max_tokens=700):
        msgs = [{"role": "system", "content": systeme}, {"role": "user", "content": prompt}]
        entree = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_dict=True, return_tensors="pt")
        with self.torch.inference_mode():
            sortie = self.model.generate(**entree, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                         temperature=max(temperature, 1e-3), top_p=top_p)
        n = entree["input_ids"].shape[1]
        return self.tok.decode(sortie[0][n:], skip_special_tokens=True).strip()


class Manuel:
    """Sans cle : ecrit chaque prompt dans un fichier ; on colle la reponse du LLM dans le fichier _reponse."""
    def __init__(self):
        self.dossier = DOSSIER / "manuel"
        self.dossier.mkdir(parents=True, exist_ok=True)
        self.n = 0
        self.manquants = []

    def __call__(self, systeme, prompt, temperature, top_p=0.9, max_tokens=None):
        self.n += 1
        q = self.dossier / f"prompt_{self.n:02d}.txt"
        r = self.dossier / f"prompt_{self.n:02d}_reponse.txt"
        q.write_text(f"=== CONSIGNES (a coller en premier) ===\n{systeme}\n\n=== DEMANDE ===\n{prompt}\n", encoding="utf-8")
        if r.exists() and r.read_text(encoding="utf-8").strip():
            return r.read_text(encoding="utf-8").strip()
        r.touch()
        self.manquants.append(q.name)
        return ""


def choisir_backend(nom, modele):
    if nom == "gemini":
        appel_gemini.modele = modele or MODELE_GEMINI
        return appel_gemini
    if nom == "qwen":
        return Qwen()
    if nom == "manuel":
        return Manuel()
    raise ValueError(nom)


# ======================================================================
# 5. VERIFICATEUR (recompense verifiable)
# ======================================================================

# un nombre ("4294", "4 294", "0,905", "-0.11") ; la source peut suivre apres 2 mots au plus
# ("4 294 images [F007]", "90,5 % des cas [F012]")
_N = r"(-?\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|-?\d+(?:[.,]\d+)?)"
NOMBRE_SOURCE = re.compile(r"(?<![\w.,])" + _N + r"\s*(%|points?)?(?:\s+[^\W\d]{1,15}){0,2}\s*\[([A-Z]\d{3,4})\]")
NOMBRE = re.compile(r"(?<![\w.,\[/-])" + _N + r"(?![\w\]/])")


def correspond(annonce, vraie, pourcent):
    """Le nombre ecrit est-il la vraie valeur, arrondie au nombre de decimales ecrit (ou en %) ?"""
    if not isinstance(vraie, (int, float)):
        return False
    texte = re.sub(r"[ \u00a0\u202f]", "", annonce).replace(",", ".")
    x = float(texte)
    decimales = len(texte.split(".")[1]) if "." in texte else 0
    tol = 0.5 * 10 ** -decimales + 1e-9
    candidats = [vraie]
    if pourcent or (abs(vraie) <= 1 and abs(x) > 1):
        candidats.append(vraie * 100)
    return any(abs(x - c) <= tol * 1.0001 for c in candidats)


def verifier_texte(texte, faits_par_id):
    """Renvoie les affirmations sourcees (justes / fausses), les sources inconnues et les nombres non sources."""
    justes, fausses, inconnues = [], [], []
    for m in NOMBRE_SOURCE.finditer(texte):
        nombre, unite, ident = m.group(1), m.group(2), m.group(3)
        f = faits_par_id.get(ident)
        if f is None:
            inconnues.append(f"{nombre} [{ident}] : source inexistante")
        elif correspond(nombre, f["valeur"], unite == "%"):
            justes.append(f"{nombre}{unite or ''} [{ident}]")
        else:
            fausses.append(f"{nombre}{unite or ''} [{ident}] : la vraie valeur est {f['valeur']} ({f['texte']})")
    # crochets mal formes, ex. « [F098 non disponible, voir F099] »
    for m in re.finditer(r"\[[^\]]*\b[A-Z]\d{3,4}\b[^\]]*\]", texte):
        if not re.fullmatch(r"\[[A-Z]\d{3,4}(\s*,\s*[A-Z]\d{3,4})*\]", m.group(0)):
            inconnues.append(f"{m.group(0)} : source mal formee (ecrire [F123] ou [F123, F124])")
    # nombres sans source (on ignore les annees, IC 95 %, numeros de section et noms comme DINOv2 / F1)
    sans_tags = NOMBRE_SOURCE.sub(" ", texte)
    sans_tags = re.sub(r"\[[A-Z]\d{3,4}\]", " ", sans_tags)
    non_sources = []
    for m in NOMBRE.finditer(sans_tags):
        n = m.group(1)
        avant = sans_tags[max(0, m.start() - 6):m.start()].lower()
        if re.fullmatch(r"(19|20)\d\d", n) or n in ("95",) or "ic" in avant or "isic" in avant:
            continue
        # numero d'une baseline (« baseline 2 », « baselines 1, 3 et 4 ») : ce n'est pas un resultat
        if re.search(r"baselines?\s*(\(?n[°o]\s*)?(\d\s*(,|et|/)\s*)*$", sans_tags[max(0, m.start() - 25):m.start()].lower()):
            continue
        debut_ligne = sans_tags.rfind("\n", 0, m.start()) + 1
        if sans_tags[debut_ligne:m.start()].strip(" #*-") == "" and sans_tags[m.end():m.end() + 1] == ".":
            continue   # "1." en debut de ligne (numero de liste ou de titre)
        non_sources.append(n)
    total = len(justes) + len(fausses) + len(inconnues)
    return {
        "affirmations_sourcees": total,
        "justes": len(justes),
        "fausses": len(fausses),
        "sources_inexistantes": len(inconnues),
        "nombres_non_sources": len(non_sources),
        "taux_exactitude": round(len(justes) / total, 4) if total else None,
        "taux_hallucination": round((len(fausses) + len(inconnues) + len(non_sources))
                                    / max(1, total + len(non_sources)), 4),
        "erreurs": fausses + inconnues + [f"{n} : nombre sans source (a sourcer ou supprimer)" for n in non_sources],
    }


def recompense(v):
    """Score utilise pour choisir la meilleure version (Best-of-N)."""
    return v["justes"] - 3 * (v["fausses"] + v["sources_inexistantes"]) - 2 * v["nombres_non_sources"]


# ======================================================================
# 6. GENERATION DU RAPPORT
# ======================================================================

def ecrire_section(llm, faits, section, temperature, n, corrections, juge=True):
    titre = section["titre"]
    faits_section = rechercher(faits, section)
    if not faits_section:
        return None
    par_id = {f["id"]: f for f in faits}
    prompt = prompt_section(section, faits_section)
    versions = []
    for _ in range(n):                                   # Best-of-N
        t = llm(SYSTEME, prompt, temperature)
        if t:
            versions.append((t, verifier_texte(t, par_id)))
    if not versions:
        return {"titre": titre, "texte": "", "verification": None, "faits": [f["id"] for f in faits_section]}
    texte, verif = max(versions, key=lambda tv: recompense(tv[1]))
    historique = [verif]
    for _ in range(corrections):                         # auto-correction guidee par le verificateur
        if not verif["erreurs"]:
            break
        nouveau = llm(SYSTEME, prompt_correction(texte, verif["erreurs"], faits_section), min(temperature, 0.2))
        if not nouveau:
            break
        v2 = verifier_texte(nouveau, par_id)
        if recompense(v2) >= recompense(verif):
            texte, verif = nouveau, v2
        historique.append(v2)
    sens_avant = sens_apres = None
    if juge:                                             # relecture du sens par un second appel (LLM juge)
        problemes = juger(llm, texte, par_id)
        sens_avant = sens_apres = len(problemes)
        if problemes:
            nouveau = llm(SYSTEME, prompt_correction(texte, problemes + verif["erreurs"], faits_section),
                          min(temperature, 0.2))
            if nouveau:
                v2 = verifier_texte(nouveau, par_id)
                if recompense(v2) >= recompense(verif):
                    texte, verif = nouveau, v2
                    sens_apres = len(juger(llm, texte, par_id))
                historique.append(v2)
        print(f"     juge : {sens_avant} probleme(s) de sens -> {sens_apres} apres correction", flush=True)
    return {"titre": titre, "texte": texte, "verification": verif, "historique": historique,
            "faits": [f["id"] for f in faits_section], "versions_generees": len(versions),
            "problemes_sens_avant": sens_avant, "problemes_sens_apres": sens_apres}


def total_verif(sections):
    tot = {k: 0 for k in ("affirmations_sourcees", "justes", "fausses", "sources_inexistantes", "nombres_non_sources")}
    for s in sections:
        if s and s["verification"]:
            for k in tot:
                tot[k] += s["verification"][k]
    tot["taux_exactitude"] = round(tot["justes"] / tot["affirmations_sourcees"], 4) if tot["affirmations_sourcees"] else None
    tot["taux_hallucination"] = round((tot["fausses"] + tot["sources_inexistantes"] + tot["nombres_non_sources"])
                                      / max(1, tot["affirmations_sourcees"] + tot["nombres_non_sources"]), 4)
    for cle in ("problemes_sens_avant", "problemes_sens_apres"):
        valeurs = [s.get(cle) for s in sections if s and s.get(cle) is not None]
        tot[cle] = sum(valeurs) if valeurs else None
    return tot


def main_generer():
    p = argparse.ArgumentParser(prog="rapport_llm.py generer")
    p.add_argument("--backend", choices=["gemini", "qwen", "manuel"], default="gemini")
    p.add_argument("--modele", default=None, help=f"modele Gemini (defaut {MODELE_GEMINI})")
    p.add_argument("--temperature", type=float, default=0.2, help="basse : texte factuel (cours, seance 2)")
    p.add_argument("--n", type=int, default=3, help="Best-of-N : versions generees par section")
    p.add_argument("--corrections", type=int, default=2, help="tours d'auto-correction")
    p.add_argument("--sans-juge", dest="juge", action="store_false", help="pas de relecture du sens par le LLM juge")
    a = p.parse_args()
    if a.backend == "manuel":
        a.n, a.corrections, a.juge = 1, 0, False
    faits = construire_faits()
    sauver_faits(faits)
    llm = choisir_backend(a.backend, a.modele)
    print(f"{len(faits)} faits extraits ; backend {a.backend}, T={a.temperature}, N={a.n}, corrections={a.corrections}")

    sections = []
    for section in SECTIONS:
        titre = section["titre"]
        print(f"- {titre}", flush=True)
        sections.append(ecrire_section(llm, faits, section, a.temperature, a.n, a.corrections, juge=a.juge))

    if isinstance(llm, Manuel) and llm.manquants:
        print(f"\nMode manuel : {len(llm.manquants)} prompt(s) dans {llm.dossier}")
        print("Pour chaque prompt_XX.txt : colle-le dans un LLM, puis colle sa reponse dans prompt_XX_reponse.txt.")
        print("Ensuite relance la meme commande : le rapport sera assemble et verifie.")
        return

    tot = total_verif(sections)
    par_id = {f["id"]: f for f in faits}
    lignes = ["# Rapport d'audit ShortcutLens", "",
              f"*Redige par un LLM ({a.backend}{', ' + appel_gemini.modele if a.backend == 'gemini' else ''}) "
              f"a partir des seuls resultats du projet (RAG), puis verifie automatiquement chiffre par chiffre. "
              f"Chaque nombre est suivi de sa source [Fxxx] : voir faits.md.*", ""]
    for s in sections:
        if s:
            lignes += [f"## {s['titre']}", "", s["texte"], ""]
    lignes += ["## Annexe : verification automatique", "",
               "| Section | affirmations sourcees | justes | fausses | sans source | exactitude | sens (juge) avant -> apres |",
               "|---|---|---|---|---|---|---|"]
    for s in sections:
        if s and s["verification"]:
            v = s["verification"]
            lignes.append(f"| {s['titre']} | {v['affirmations_sourcees']} | {v['justes']} | "
                          f"{v['fausses'] + v['sources_inexistantes']} | {v['nombres_non_sources']} | {v['taux_exactitude']} | "
                          f"{s.get('problemes_sens_avant')} -> {s.get('problemes_sens_apres')} |")
    lignes.append(f"| **Total** | {tot['affirmations_sourcees']} | {tot['justes']} | "
                  f"{tot['fausses'] + tot['sources_inexistantes']} | {tot['nombres_non_sources']} | **{tot['taux_exactitude']}** | "
                  f"{tot['problemes_sens_avant']} -> {tot['problemes_sens_apres']} |")
    lignes += ["", "### Sources citees", ""]
    cites = sorted({i for s in sections if s for i in re.findall(r"\[([A-Z]\d{3,4})\]", s["texte"])})
    lignes += [f"- [{i}] {par_id[i]['valeur']} -- {par_id[i]['texte']} ({par_id[i]['source']})" for i in cites if i in par_id]

    DOSSIER.mkdir(parents=True, exist_ok=True)
    (DOSSIER / "rapport_audit.md").write_text("\n".join(lignes), encoding="utf-8")
    (DOSSIER / "verification.json").write_text(json.dumps(
        {"backend": a.backend, "modele": appel_gemini.modele if a.backend == "gemini" else a.backend,
         "temperature": a.temperature, "best_of_n": a.n, "corrections": a.corrections, "juge": a.juge,
         "total": tot, "sections": sections}, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n===== VERIFICATION AUTOMATIQUE =====")
    print(f"Affirmations chiffrees sourcees : {tot['affirmations_sourcees']}")
    print(f"Justes : {tot['justes']}   fausses : {tot['fausses'] + tot['sources_inexistantes']}   "
          f"nombres sans source : {tot['nombres_non_sources']}")
    print(f"Taux d'exactitude : {tot['taux_exactitude']}   taux d'hallucination : {tot['taux_hallucination']}")
    if tot["problemes_sens_avant"] is not None:
        print(f"Problemes de sens (LLM juge) : {tot['problemes_sens_avant']} avant correction, "
              f"{tot['problemes_sens_apres']} apres")
    for s in sections:
        if s and s["verification"] and s["verification"]["erreurs"]:
            print(f"  {s['titre']} :")
            for e in s["verification"]["erreurs"]:
                print(f"     - {e}")
    print(f"\nRapport : {DOSSIER / 'rapport_audit.md'}")


# ======================================================================
# 7. EXPERIENCE : hallucinations selon RAG, few-shot et temperature
# ======================================================================

# (nom, mode) ; mode : "libre" = aucun fait et aucune regle anti-invention (LLM "nu"),
# "sans_valeurs" = sources donnees sans leurs valeurs (le LLM doit refuser d'inventer),
# "rag" / "rag_few" = valeurs fournies, sans / avec l'exemple few-shot
CONDITIONS = [
    ("sans_rag_libre", "libre"),
    ("sans_valeurs", "sans_valeurs"),
    ("rag_zero_shot", "rag"),
    ("rag_few_shot", "rag_few"),
]

SYSTEME_LIBRE = ("Tu es un auditeur scientifique en deep learning. Tu rediges en francais une section chiffree "
                 "du rapport d'audit du projet ShortcutLens (raccourcis visuels dans un classifieur DINOv2 de lesions "
                 "cutanees ISIC 2019 ; carre de couleur synthetique ; detecteur combine compare a des baselines).")


def prompt_experience(mode, section, faits_section):
    if mode == "libre":
        return (f"SECTION A ECRIRE : {section['titre']}\n\nDonne les resultats chiffres (AUROC, AUPRC, F1, intervalles de "
                "confiance, comparaison aux baselines). Paragraphe de 120 a 250 mots.")
    return prompt_section(section, faits_section, few_shot=(mode == "rag_few"), avec_valeurs=(mode != "sans_valeurs"))


def main_experience():
    p = argparse.ArgumentParser(prog="rapport_llm.py experience")
    p.add_argument("--backend", choices=["gemini", "qwen"], default="gemini")
    p.add_argument("--modele", default=None)
    p.add_argument("--temperatures", default="0.2,1.0")
    p.add_argument("--repetitions", type=int, default=3)
    a = p.parse_args()
    faits = construire_faits()
    sauver_faits(faits)
    par_id = {f["id"]: f for f in faits}
    llm = choisir_backend(a.backend, a.modele)
    section = SECTIONS[3]                                    # la section "detection" (la plus chiffree)
    faits_section = rechercher(faits, section)
    temps = [float(t) for t in a.temperatures.split(",")]
    lignes = []
    for nom, mode in CONDITIONS:
        for t in temps:
            for r in range(a.repetitions):
                systeme = SYSTEME_LIBRE if mode == "libre" else SYSTEME
                texte = llm(systeme, prompt_experience(mode, section, faits_section), t)
                v = verifier_texte(texte, par_id)
                lignes.append({"condition": nom, "temperature": t, "repetition": r + 1, **{
                    k2: v[k2] for k2 in ("affirmations_sourcees", "justes", "fausses", "sources_inexistantes",
                                         "nombres_non_sources", "taux_exactitude", "taux_hallucination")}})
                print(f"{nom:15s} T={t}  #{r + 1} : exactitude {v['taux_exactitude']}  hallucination {v['taux_hallucination']}",
                      flush=True)
    import pandas as pd
    df = pd.DataFrame(lignes)
    DOSSIER.mkdir(parents=True, exist_ok=True)
    df.to_csv(DOSSIER / f"experience_{a.backend}.csv", index=False)
    df["chiffres_ecrits"] = df["affirmations_sourcees"] + df["nombres_non_sources"]
    resume = df.groupby(["condition", "temperature"], sort=False)[[
        "chiffres_ecrits", "justes", "taux_exactitude", "taux_hallucination"]].mean().round(3)
    print("\n===== EXPERIENCE : moyenne par condition =====")
    print(resume.to_string())
    try:
        tableau = resume.to_markdown()
    except ImportError:              # to_markdown demande le paquet "tabulate"
        tableau = resume.to_string()
    (DOSSIER / f"experience_{a.backend}.md").write_text(tableau, encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4))
        piv = df.groupby(["condition", "temperature"], sort=False)["taux_hallucination"].mean().unstack()
        piv.plot.bar(ax=ax, rot=0)
        ax.set_ylabel("taux d'hallucination (verifie)")
        ax.set_title(f"Hallucinations du LLM ({a.backend}) selon RAG, few-shot et temperature")
        ax.legend(title="temperature")
        fig.tight_layout()
        fig.savefig(DOSSIER / f"experience_{a.backend}.png", dpi=130)
        print(f"Figure : {DOSSIER / f'experience_{a.backend}.png'}")
    except ImportError:
        pass


# ======================================================================
# 8. RAPPORT PDF (resume ecrit par le LLM + sections verifiees + figures)
# ======================================================================

# figures du projet placees apres chaque section (celles qui n'existent pas sont sautees)
FIGURES = {
    "1.": [("previews/synthetic_artifacts.png", "Exemples d'images avec le carré coloré synthétique (partie 1).")],
    "2.": [("analysis/matrices_confusion_full_test.png", "Matrices de confusion sur le test final (régression logistique)."),
           ("analysis/balanced_accuracy.png", "Balanced accuracy des modèles propre et biaisé selon la couleur du carré.")],
    "3.": [("analysis/counterfactual_effects.png", "Changements de prédiction quand on change la couleur du carré."),
           ("analysis/audit_signal_histogramme.png", "Distribution du score de sensibilité à la couleur.")],
    "4.": [("detection/courbes_test_full.png", "Courbes ROC et précision-rappel du détecteur sur le test final."),
           ("detection/courbes_val_full.png", "Courbes ROC et précision-rappel du détecteur en validation.")],
}

RESUME_DEMANDE = """Voici les sections deja verifiees du rapport d'audit. Ecris le RESUME du rapport (abstract) :
130 a 200 mots, un seul paragraphe : objectif, methode, 3 ou 4 resultats chiffres les plus importants
(test final en priorite), conclusion. Garde EXACTEMENT les memes valeurs et les memes sources [Fxxx]
que dans les sections, n'ajoute aucun autre nombre.

SECTIONS :
"""


def lire_rapport_md(fichier):
    """Decoupe rapport_audit.md en (titre, texte) ; s'arrete a l'annexe."""
    sections, titre, lignes = [], None, []
    for ligne in fichier.read_text(encoding="utf-8").splitlines():
        if ligne.startswith("## Annexe"):
            break
        if ligne.startswith("## "):
            if titre:
                sections.append((titre, "\n".join(lignes).strip()))
            titre, lignes = ligne[3:].strip(), []
        elif titre:
            lignes.append(ligne)
    if titre:
        sections.append((titre, "\n".join(lignes).strip()))
    return sections


def ecrire_resume(llm, sections, par_id, n=3):
    texte_sections = "\n\n".join(f"{t}\n{x}" for t, x in sections)
    prompt = RESUME_DEMANDE + texte_sections
    versions = []
    for _ in range(n):
        t = llm(SYSTEME, prompt, 0.2)
        if t:
            versions.append((t, verifier_texte(t, par_id)))
    if not versions:
        return "", None
    texte, verif = max(versions, key=lambda tv: recompense(tv[1]))
    if verif["erreurs"]:
        nouveau = llm(SYSTEME, prompt_correction(texte, verif["erreurs"], []) + "\n\nSECTIONS :\n" + texte_sections, 0.2)
        if nouveau and recompense(verifier_texte(nouveau, par_id)) >= recompense(verif):
            texte, verif = nouveau, verifier_texte(nouveau, par_id)
    return texte, verif


def polices():
    """Police avec accents et symboles : Arial sous Windows, DejaVu sous Linux, sinon Helvetica."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    essais = [
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
         "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf"),
        ("/Library/Fonts/Arial.ttf", "/Library/Fonts/Arial Bold.ttf", "/Library/Fonts/Arial Italic.ttf"),
    ]
    for normal, gras, italique in essais:
        if all(Path(f).exists() for f in (normal, gras, italique)):
            pdfmetrics.registerFont(TTFont("Texte", normal))
            pdfmetrics.registerFont(TTFont("Texte-Gras", gras))
            pdfmetrics.registerFont(TTFont("Texte-Italique", italique))
            pdfmetrics.registerFontFamily("Texte", normal="Texte", bold="Texte-Gras", italic="Texte-Italique",
                                          boldItalic="Texte-Gras")
            return "Texte", "Texte-Gras"
    return "Helvetica", "Helvetica-Bold"


def en_html(texte, gris="#8a8a8a"):
    """Markdown simple (gras, italique) -> balises reportlab ; les sources [Fxxx] en petit gris."""
    texte = texte.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    texte = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", texte)
    texte = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", texte)
    return re.sub(r"\[([A-Z]\d{3,4})\]", rf'<font size="6.5" color="{gris}">[\1]</font>', texte)


def main_pdf():
    p = argparse.ArgumentParser(prog="rapport_llm.py pdf")
    p.add_argument("--backend", choices=["gemini", "qwen", "aucun"], default="gemini",
                   help="LLM qui ecrit le resume ('aucun' : PDF sans resume)")
    p.add_argument("--modele", default=None)
    p.add_argument("--auteurs", default="", help='ex. --auteurs "Prenom Nom, Prenom Nom"')
    p.add_argument("--titre", default="Audit des raccourcis visuels d'un classifieur de lésions cutanées")
    a = p.parse_args()
    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import (Image as ImagePdf, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                        Spacer, Table, TableStyle)
    except ImportError:
        sys.exit("Il manque reportlab : python -m pip install reportlab")

    fichier_md = DOSSIER / "rapport_audit.md"
    if not fichier_md.exists():
        sys.exit("Pas encore de rapport : lance d'abord  python scripts/rapport_llm.py generer")
    faits = charger_faits()
    par_id = {f["id"]: f for f in faits}
    sections = lire_rapport_md(fichier_md)
    verif_json = DOSSIER / "verification.json"
    infos = json.loads(verif_json.read_text(encoding="utf-8")) if verif_json.exists() else {}

    resume, verif_resume = "", None
    if a.backend != "aucun":
        print("Resume ecrit par le LLM...", flush=True)
        resume, verif_resume = ecrire_resume(choisir_backend(a.backend, a.modele), sections, par_id)
        if verif_resume:
            print(f"  resume : {verif_resume['justes']} chiffres justes, {verif_resume['fausses']} faux, "
                  f"{verif_resume['nombres_non_sources']} sans source")

    police, police_gras = polices()
    bleu = colors.HexColor("#1f3b63")
    st = {
        "titre": ParagraphStyle("titre", fontName=police_gras, fontSize=22, leading=28, alignment=TA_CENTER,
                                textColor=bleu, spaceAfter=12),
        "sous": ParagraphStyle("sous", fontName=police, fontSize=12, leading=16, alignment=TA_CENTER,
                               textColor=colors.HexColor("#444444"), spaceAfter=6),
        "h1": ParagraphStyle("h1", fontName=police_gras, fontSize=14, leading=18, textColor=bleu,
                             spaceBefore=14, spaceAfter=8, keepWithNext=1),
        "texte": ParagraphStyle("texte", fontName=police, fontSize=10.5, leading=15, alignment=TA_JUSTIFY,
                                spaceAfter=7),
        "liste": ParagraphStyle("liste", fontName=police, fontSize=10.5, leading=15, leftIndent=14,
                                bulletIndent=4, spaceAfter=3),
        "legende": ParagraphStyle("legende", fontName=police, fontSize=8.5, leading=11, alignment=TA_CENTER,
                                  textColor=colors.HexColor("#555555"), spaceAfter=10),
        "petit": ParagraphStyle("petit", fontName=police, fontSize=7.5, leading=9.5),
        "cadre": ParagraphStyle("cadre", fontName=police, fontSize=10, leading=14, alignment=TA_JUSTIFY),
    }

    def figure(chemin, legende, largeur=15.5 * cm, hauteur_max=10.5 * cm):
        from PIL import Image as PILImage
        w, h = PILImage.open(chemin).size
        l = largeur
        if l * h / w > hauteur_max:
            l = hauteur_max * w / h
        return KeepTogether([ImagePdf(str(chemin), width=l, height=l * h / w), Spacer(1, 4),
                             Paragraph(legende, st["legende"])])

    def tableau(lignes, largeurs, entete=True, taille=8.5):
        cellules = [[Paragraph(str(c), ParagraphStyle("c", parent=st["petit"], fontSize=taille,
                                                       leading=taille + 2.5)) for c in l] for l in lignes]
        t = Table(cellules, colWidths=largeurs, repeatRows=1 if entete else 0)
        style = [("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#bbbbbb")),
                 ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]
        if entete:
            style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e6ecf4"))]
        t.setStyle(TableStyle(style))
        return t

    def paragraphes(texte):
        elements = []
        for bloc in re.split(r"\n\s*\n", texte.strip()):
            lignes = [x.strip() for x in bloc.splitlines() if x.strip()]
            if lignes and all(re.match(r"^([-*]|\d+[.)])\s+", x) for x in lignes):
                for x in lignes:
                    elements.append(Paragraph(en_html(re.sub(r"^([-*]|\d+[.)])\s+", "", x)), st["liste"], bulletText="•"))
            elif lignes:
                elements.append(Paragraph(en_html(" ".join(lignes)), st["texte"]))
        return elements

    modele = infos.get("modele") or (appel_gemini.modele if infos.get("backend") == "gemini" else infos.get("backend", "?"))
    tot = infos.get("total", {})
    histoire = [Spacer(1, 3.5 * cm), Paragraph("Rapport d'audit ShortcutLens", st["titre"]),
                Paragraph(a.titre, st["sous"]), Spacer(1, 0.4 * cm)]
    if a.auteurs:
        histoire.append(Paragraph(a.auteurs, st["sous"]))
    histoire.append(Paragraph(time.strftime("%d/%m/%Y"), st["sous"]))
    histoire.append(Spacer(1, 1.5 * cm))
    note = (f"Texte rédigé par un LLM ({modele}) à partir des seuls résultats du projet (RAG sur "
            f"{len(faits)} faits extraits des fichiers de résultats), avec exemple few-shot, température "
            f"{infos.get('temperature', 0.2)}, meilleure de {infos.get('best_of_n', 3)} versions et "
            f"{infos.get('corrections', 2)} tours d'auto-correction"
            f"{', puis relecture du sens par un LLM juge' if infos.get('juge') else ''}. Chaque nombre est suivi de sa source "
            f"<font color='#8a8a8a'>[Fxxx]</font> (annexe B) et a été vérifié automatiquement : "
            f"<b>{tot.get('justes', '?')} chiffres justes sur {tot.get('affirmations_sourcees', '?')}</b>, "
            f"{tot.get('fausses', 0) + tot.get('sources_inexistantes', 0)} faux, "
            f"{tot.get('nombres_non_sources', 0)} sans source.")
    cadre = Table([[Paragraph(note, st["cadre"])]], colWidths=[15 * cm])
    cadre.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.8, bleu),
                               ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f6fa")),
                               ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                               ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    histoire += [cadre, PageBreak()]

    if resume:
        histoire += [Paragraph("Résumé", st["h1"])] + paragraphes(resume)
    for titre, texte in sections:
        histoire.append(Paragraph(en_html(titre), st["h1"]))
        histoire += paragraphes(texte)
        for chemin, legende in FIGURES.get(titre.split()[0], []):
            if (OUT / chemin).exists():
                histoire.append(figure(OUT / chemin, legende))

    # annexe A : la verification et l'experience
    histoire += [PageBreak(), Paragraph("Annexe A. Vérification automatique et expérience sur les hallucinations", st["h1"])]
    histoire.append(Paragraph(
        "Deux contrôles successifs : un vérificateur programmatique compare chaque nombre à sa source ; puis un "
        "second appel au LLM, utilisé comme juge (température 0), relit le sens (fait attribué au mauvais modèle, "
        "verdict déformé, conclusion non soutenue). Les problèmes trouvés sont renvoyés au LLM pour correction.",
        st["texte"]))
    lignes = [["Section", "chiffres sourcés", "justes", "faux", "sans source", "sens : avant → après"]]
    for s in infos.get("sections", []):
        if s and s.get("verification"):
            v = s["verification"]
            sens = "-" if s.get("problemes_sens_avant") is None else f"{s['problemes_sens_avant']} → {s['problemes_sens_apres']}"
            lignes.append([s["titre"], v["affirmations_sourcees"], v["justes"],
                           v["fausses"] + v["sources_inexistantes"], v["nombres_non_sources"], sens])
    if verif_resume:
        lignes.append(["Résumé", verif_resume["affirmations_sourcees"], verif_resume["justes"],
                       verif_resume["fausses"] + verif_resume["sources_inexistantes"],
                       verif_resume["nombres_non_sources"], "-"])
    if len(lignes) > 1:
        histoire += [tableau(lignes, [6 * cm, 2.2 * cm, 1.5 * cm, 1.3 * cm, 2 * cm, 3 * cm]), Spacer(1, 10)]
    for backend in ("gemini", "qwen"):
        csv = DOSSIER / f"experience_{backend}.csv"
        if not csv.exists():
            continue
        import pandas as pd
        df = pd.read_csv(csv)
        df["chiffres_ecrits"] = df["affirmations_sourcees"] + df["nombres_non_sources"]
        r = df.groupby(["condition", "temperature"], sort=False).agg(
            essais=("repetition", "size"), chiffres=("chiffres_ecrits", "mean"), justes=("justes", "mean"),
            hallu=("taux_hallucination", "mean")).reset_index()
        histoire.append(Paragraph(
            f"Expérience ({backend}) : même section « détection » écrite dans 4 conditions et à 2 températures. "
            "<i>sans_rag_libre</i> : aucun fait fourni ; <i>sans_valeurs</i> : sources sans leurs valeurs ; "
            "<i>rag_zero_shot</i> / <i>rag_few_shot</i> : faits fournis, sans / avec exemple. "
            "Hallucination = chiffres faux, sources inventées ou chiffres sans source, sur tous les chiffres écrits.",
            st["texte"]))
        lignes = [["condition", "T", "essais", "chiffres écrits", "justes et sourcés", "hallucination"]]
        lignes += [[x.condition, x.temperature, x.essais, f"{x.chiffres:.1f}", f"{x.justes:.1f}", f"{100 * x.hallu:.0f} %"]
                   for x in r.itertuples()]
        histoire += [tableau(lignes, [3.8 * cm, 1.2 * cm, 1.5 * cm, 2.6 * cm, 3 * cm, 2.5 * cm]), Spacer(1, 8)]
        png = DOSSIER / f"experience_{backend}.png"
        if png.exists():
            histoire.append(figure(png, f"Taux d'hallucination mesuré par le vérificateur ({backend})."))

    # annexe B : les sources citees
    cites = sorted({i for _, x in sections for i in re.findall(r"\[([A-Z]\d{3,4})\]", x + " " + resume)})
    histoire += [PageBreak(), Paragraph("Annexe B. Sources des chiffres cités", st["h1"]),
                 Paragraph("Chaque identifiant renvoie à une valeur lue automatiquement dans les fichiers de "
                           "résultats du projet (base complète : outputs/rapport/faits.md).", st["texte"])]
    lignes = [["id", "valeur", "signification", "fichier"]]
    for i in cites:
        if i in par_id:
            f = par_id[i]
            v = f["valeur"]
            lignes.append([i, round(v, 4) if isinstance(v, float) else v, f["texte"], f["source"].replace("outputs/", "")])
    histoire.append(tableau(lignes, [1.1 * cm, 1.9 * cm, 7.4 * cm, 6.2 * cm], taille=6.5))

    def pied(canvas, doc):
        canvas.saveState()
        canvas.setFont(police, 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        canvas.drawString(2 * cm, 1.2 * cm, "ShortcutLens - rapport d'audit rédigé par LLM et vérifié automatiquement")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, str(doc.page))
        canvas.restoreState()

    sortie = DOSSIER / "rapport_audit.pdf"
    doc = SimpleDocTemplate(str(sortie), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                            topMargin=2 * cm, bottomMargin=2 * cm, title="Rapport d'audit ShortcutLens",
                            author=a.auteurs or "ShortcutLens")
    doc.build(histoire, onLaterPages=pied)
    if resume:
        (DOSSIER / "resume.md").write_text(resume, encoding="utf-8")
    print(f"PDF : {sortie}")


# ======================================================================
# 9. COMMANDES
# ======================================================================

def main_faits():
    faits = construire_faits()
    sauver_faits(faits)
    sources = sorted({f["source"] for f in faits})
    print(f"{len(faits)} faits extraits de {len(sources)} fichiers :")
    for s in sources:
        print("  -", s)
    print(f"Base de faits lisible : {DOSSIER / 'faits.md'}")


def main_verifier():
    p = argparse.ArgumentParser(prog="rapport_llm.py verifier")
    p.add_argument("fichier", nargs="?", default=str(DOSSIER / "rapport_audit.md"))
    a = p.parse_args()
    faits = charger_faits()
    texte = Path(a.fichier).read_text(encoding="utf-8").split("## Annexe")[0]
    v = verifier_texte(texte, {f["id"]: f for f in faits})
    print(json.dumps({k: v[k] for k in v if k != "erreurs"}, ensure_ascii=False, indent=1))
    for e in v["erreurs"]:
        print("  -", e)


def main():
    commandes = {"faits": main_faits, "generer": main_generer, "verifier": main_verifier,
                 "experience": main_experience, "pdf": main_pdf}
    if len(sys.argv) < 2 or sys.argv[1] not in commandes:
        print("Usage : python scripts/rapport_llm.py [faits|generer|verifier|experience|pdf] ...")
        sys.exit(1)
    commandes[sys.argv.pop(1)]()


if __name__ == "__main__":
    main()
