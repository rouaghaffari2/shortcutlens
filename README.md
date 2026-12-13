# ShortcutLens — Audit des raccourcis visuels

Mini-projet de deep learning : tester si un classifieur de lésions cutanées exploite un **marqueur coloré artificiel** (partie 1) ou des **artefacts naturels** des photos ISIC — cadre noir du dermatoscope, règle (partie 2) — plutôt que les seules caractéristiques visuelles pertinentes.

**Usage : un menu unique**, depuis la racine du dossier :

```bash
python shortcutlens.py
```

## 1. Installer le projet

Prévoir Python **3.12**, une connexion Internet lors de la première utilisation pour télécharger les poids de `facebook/dinov2-small`, et assez d'espace disque pour les images, caches et sorties.

```bash
cd shortcutlens
python3.12 -m venv .venv
source .venv/bin/activate          # macOS / Linux
python -m pip install -r requirements.txt
python shortcutlens.py
```

Sous Windows, activer l'environnement avec `.venv\Scripts\activate`.

Le CPU fonctionne, y compris sur Mac Intel, mais les premières extractions DINOv2 sont coûteuses. Aucune option de ligne de commande n'est requise pour suivre le pipeline usuel.

## 2. Déposer les données ISIC 2019

Les **images originales** ne sont pas incluses dans ce dépôt. Placer l'extraction de la base ISIC 2019 sous la forme :

```text
shortcutlens/
├── shortcutlens.py
├── requirements.txt
├── README.md
├── scripts/
│   ├── prepare_data.py
│   ├── train_dinov2.py
│   ├── interventions.py
│   ├── detector.py
│   ├── analyze_shortcuts.py
│   ├── artifacts_naturels.py
│   └── interventions_naturels.py
└── Donnees/
    └── archive/
        ├── ISIC_2019_Training_GroundTruth.csv
        ├── ISIC_2019_Training_Metadata.csv
        ├── AK/       # Images .jpg classées par diagnostic
        ├── BCC/
        ├── BKL/
        ├── DF/
        ├── MEL/
        ├── NV/
        ├── SCC/
        └── VASC/
```

Le logiciel utilise les deux CSV officiels pour connaître la classe et, lorsqu'il existe, l'identifiant de lésion. Les chemins locaux sont reconstruits : les chemins absolus d'un ancien ordinateur ne sont pas nécessaires.

## 3. Exécuter le pipeline de validation

Lancer `python shortcutlens.py` puis choisir **dans cet ordre** :

1. **Préparer les données** : créer `data/dataset.csv`, `data/splits.csv` et `data/artifact_manifest.csv`. Avec les paramètres du projet, 5 987 images sont sélectionnées : 4 294 train, 845 validation et 848 test. La séparation est groupée par `lesion_id` lorsque connu.
2. **Entraîner un classifieur** : sélectionner **1 = Régression logistique** pour le protocole de référence. Deux têtes sont entraînées sur des embeddings DINOv2 *gelés*, l'une sur des images propres, l'autre sur des images dont environ 90 % portent le marqueur de classe. Les 3 conditions de validation (sans carré, couleur correcte, mauvaise couleur) sont évaluées. Les matrices de confusion sont ouvertes automatiquement.
3. **Calculer les interventions** : générer les images marquées, puis effacer le marqueur ou une zone témoin avec *inpainting*. Le programme calcule les variations de probabilités et d'embeddings, séparément pour modèles propre et biaisé.
4. **Évaluer le détecteur** : comparer le score softmax, les variations de probabilité, les distances latentes, le contrôle aléatoire et un détecteur logistique combiné. La validation croisée se fait en **5 plis groupés par lésion**. Chaque seuil F1 est choisi sur les plis d'apprentissage du détecteur, pas sur son pli évalué.
5. **Analyser les raccourcis** : sélectionner **3 = les deux analyses**, pour les changements de prédiction et le score de variation totale (TV). Le sous-choix **4** calcule les **intervalles de confiance à 95 %** (bootstrap par lésion) des AUROC/AUPRC du détecteur et de l'écart entre ShortcutLens et chaque autre méthode, en lecture seule des scores.
6. **Vérifier les fichiers disponibles** : contrôle de présence des principales sorties.

Autres choix du menu :

- **11. Chaîne complète de vérification** : enchaîne toutes les étapes de validation (parties 1 et 2) en réutilisant les caches et affiche un bilan OK / ÉCHEC par étape.
- **12. Changer de classifieur** : régression logistique (référence), MLP ou SVM. Les étapes 3, 4, 5, 10 et 11 utilisent alors les fichiers de ce classifieur (`*_mlp_e160_full`, `*_svm_full`) ; ceux de la régression logistique ne sont pas modifiés. Le TEST final reste figé sur la régression logistique.

## 3 bis. Partie 2 : artefacts naturels

Le cadre noir et la règle sont présents dans les vraies images ISIC, sans intervention de notre part.

7. **Détecter les artefacts naturels** (`artifacts_naturels.py detect`) : CLIP (zero-shot) et méthodes simples OpenCV (bords sombres, lignes parallèles) ; un masque est enregistré pour chaque cadre / règle.
8. **Annoter / vérifier à la main** (`artifacts_naturels.py annotate`) : 201 images annotées (141 + 60 tirées au hasard). Le mode *vérifier* permet de relire une annotation existante et marque les images relues (`verifie = 1`).
9. **Régler les seuils** (`artifacts_naturels.py calibrate`) : pour chaque type, choix de la source (CLIP, simple ou les deux) et du seuil qui maximise le F1 sur l'annotation → `outputs/artifacts_naturels/seuils.json`. Sont retenus : **cadre** (F1 0,94), **règle** (0,67), **poils** (0,64) ; encre, bulles et pastille sont désactivées (non fiables). Ces F1 sont optimistes (seuils choisis et évalués sur les mêmes images). Relancer ensuite le choix 7 pour appliquer les seuils.
10. **Interventions naturelles** (`interventions_naturels.py`) : sur le modèle *propre*, on efface le cadre ou la règle et on compare à trois contrôles : zone de même nombre de pixels ailleurs, remplissage par couleur moyenne, et surtout **masque transplanté** (la forme exacte de l'artefact effacée sur une image qui n'en a pas). Le lien artefact / classe dans le train est mesuré par le V de Cramér.

Résultat de validation : le cadre est associé à la classe (V de Cramér = 0,33 ; 61 % des AK contre 12 % des NV), mais avec le contrôle par masque transplanté, l'effacer ne perturbe pas plus les classifieurs (logreg et MLP) qu'effacer la même forme sur de la peau : **pas de preuve que les classifieurs exploitent le cadre ou la règle**. Le contrôle plus simple (zone plus petite) donnait une fausse alerte.

**Ne pas refaire l'étape 1 après l'entraînement** : un changement de splits/manifeste rendrait les caches et modèles incompatibles.

Toutes les sorties calculées sont dans `outputs/` et les embeddings en cache sous `data/feature_cache/`. Le programme peut être relancé sans effacer ces fichiers.

## 4. Évaluation finale indépendante — uniquement après validation

**Ne lancer cette étape qu'une fois tous les choix figés**, jamais pour rechercher le meilleur modèle ou ajuster un seuil.

Le menu propose **13. TEST FINAL indépendant**. Il :

- vérifie que les **848 images de test** sont dans des groupes de lésions séparés des images train/val ;
- vérifie la présence des modèles logistiques et des résultats de validation ;
- enregistre des **empreintes SHA-256** du manifeste, des modèles et des signaux de validation dans `outputs/final_protocol.json`, avant toute prédiction sur test ;
- exige de taper exactement **TEST FINAL** ;
- évalue **sans réentraînement** les classifieurs sauvegardés sur les images de test propres, avec marqueur correct et avec marqueur incorrect ; crée `outputs/dinov2/results_full_test.json` et les matrices ;
- calcule les interventions sur test sans entraîner les classifieurs ;
- **entraîne uniquement le détecteur sur la validation**, choisit ses seuils sur validation puis calcule ses AUROC, AUPRC et F1 sur test ; crée `outputs/detection/results_synthetique_test_full.json` ;
- applique les interventions de la **partie 2** (seuils et contrôles figés sur validation) aux images de test ; crée `outputs/artifacts_naturels/results_naturel_test_full.json`.

Après le gel du protocole, la chaîne complète (choix 11) ne recalcule plus l'entraînement, les interventions ni le détecteur de la régression logistique ; les intervalles de confiance du test se lisent avec `python scripts/analyze_shortcuts.py ic --split test`.

Une sortie de test déjà complète **n'est pas recalculée**. Si une phase est interrompue, on peut reprendre par l'option 13 sans refaire les phases terminées, à condition que les empreintes des éléments figés soient inchangées.

Les fonctions de test des modules individuels requièrent elles aussi une confirmation. **Ne pas utiliser les performances du test pour refaire les choix de modèles, de paramètres ou de seuils.**

## 4 bis. Rapport d'audit rédigé par un LLM (choix 14)

`scripts/rapport_llm.py` applique les notions de la séance 2 (LLM) au projet :

- **RAG** : le LLM ne reçoit que des *faits* extraits automatiquement de nos fichiers `results_*.json` (base `outputs/rapport/faits.md`, chaque fait a un identifiant `[F123]`). Pour chaque section, les faits utiles sont retrouvés par similarité TF-IDF.
- **In-context learning** : le prompt contient un exemple de bon et de mauvais paragraphe (few-shot).
- **Décodage** : température basse (0,2) et top-p 0,9 pour un texte factuel.
- **Vérificateur programmatique** (comme les récompenses vérifiables du RLVR) : chaque nombre doit être suivi de sa source `[Fxxx]` ; le programme vérifie la valeur (arrondis et pourcentages acceptés), repère les sources inventées et les nombres sans source.
- **Plan par section** : pour chaque section, nous donnons au LLM ce qu'il faut démontrer (sans aucun chiffre) et les faits indispensables ; il choisit et interprète les chiffres au lieu de tout énumérer.
- **Best-of-N + auto-correction** : 3 versions par section, le vérificateur garde la meilleure, puis renvoie ses erreurs au LLM (2 tours).
- **LLM juge** : le vérificateur ne contrôle que les nombres ; un second appel au LLM (température 0) relit le sens (fait attribué au mauvais modèle, verdict déformé, conclusion non soutenue) et ses remarques sont renvoyées pour correction.
- **Expérience** : taux d'hallucination mesuré *sans RAG* (sources sans valeurs), *avec RAG* et *avec RAG + few-shot*, à T = 0,2 et 1,0 ; possible aussi avec **Qwen2.5-0.5B-Instruct** en local (modèle du TP) pour comparer un petit et un grand modèle.

Utilisation (la clé n'est jamais écrite dans un fichier) :

```powershell
$env:GEMINI_API_KEY="..."        # Windows PowerShell, valable pour la session
python shortcutlens.py            # choix 14
```

Rapport PDF : `python scripts/rapport_llm.py pdf --auteurs "Prénom Nom, Prénom Nom"` (choix 14 → 7, demande `pip install reportlab`). Le LLM écrit en plus le résumé (lui aussi vérifié) ; le PDF contient les sections, les figures du projet, la vérification, l'expérience et la table des sources → `outputs/rapport/rapport_audit.pdf`.

Sans clé : choix 14 → 3 (mode manuel) écrit les prompts dans `outputs/rapport/manuel/` ; on colle les réponses d'un LLM à côté puis on relance. Sorties : `outputs/rapport/rapport_audit.md` (avec annexe de vérification), `verification.json`, `experience_*.csv/.png`.

## 5. Comment interpréter les métriques ?

- **Balanced accuracy** : moyenne des rappels des 8 classes, adaptée à leur déséquilibre.
- **Flips** : proportion de prédictions qui changent quand la couleur synthétique est inversée.
- **Score TV** : demi-somme des écarts absolus entre les vecteurs de probabilités des deux variantes de couleur. C'est un indicateur de sensibilité, pas une preuve médicale.
- **AUROC** : discrimination du détecteur entre ses cas positifs/négatifs expérimentaux. Ce n'est pas un pourcentage d'accuracy.
- **AUPRC** : aire de précision-rappel, à contextualiser par la fréquence des cas positifs.
- **F1** : compromis précision/rappel à un seuil de décision (choisi sans utiliser les étiquettes du test).

Le cas positif « raccourci » est défini **opérationnellement** : la prédiction sur l'image marquée correspond à la classe de sa couleur alors que l'image propre ne conduisait pas à cette classe. Cette définition n'est **pas** une annotation clinique externe.

## 6. Limites et reproductibilité

- **Artefacts synthétiques contrôlés** : l'expérience ne démontre pas la détection universelle de raccourcis inconnus ou de biais réels.
- Le masque aléatoire évite une zone centrale *supposée* contenir la lésion ; il n'utilise pas de segmentation dermatologique vérifiée.
- L'*inpainting* peut lui-même modifier la représentation visuelle : comparer systématiquement au contrôle aléatoire.
- Plusieurs vues d'une lésion forment un même groupe ; **les images sans `lesion_id` reçoivent un ID propre**. Cela n'exclut pas complètement les doublons de patients/lesions non identifiés.
- Les variantes `correct` et `wrong` du même cliché ne sont pas des observations indépendantes. Les résultats portent sur 845 images de validation (406 groupes de lésions), puis 848 images de test, pas sur 1 690 personnes différentes.
- Partie 2 : la détection automatique des artefacts est imparfaite (encre, bulles, pastille non fiables) ; les 201 annotations de référence n'ont pas été validées par un dermatologue et peuvent être relues (mode *vérifier*). Le contrôle par zone aléatoire est plus petit que les grands cadres, d'où le contrôle par masque transplanté.
- Un logiciel médical ne peut pas être validé à partir de ces résultats de projet pédagogique.

## 7. Organisation du code

```text
scripts/prepare_data.py        # Base ISIC, splits, marqueurs
scripts/train_dinov2.py        # Embeddings DINOv2, entraînement, classification
scripts/interventions.py       # Manipulations contrefactuelles, signaux
scripts/detector.py            # Détecteur, validation croisée, test
scripts/analyze_shortcuts.py   # Audit, statistiques, figures et intervalles de confiance
scripts/artifacts_naturels.py  # Partie 2 : détection, annotation, réglage des seuils
scripts/interventions_naturels.py # Partie 2 : effacement des artefacts naturels + contrôles
scripts/rapport_llm.py         # Rapport d'audit par LLM (RAG) + vérificateur automatique
shortcutlens.py                # Interface principale
```

Les données originales, caches, environnements et modèles lourds doivent rester locaux ; ne pas les ajouter à GitHub. Les modules scientifiques peuvent toujours s'utiliser séparément, mais le **menu est la méthode recommandée**.

**Licence / source des données :** respecter les conditions d'utilisation d'ISIC 2019 et citer ce jeu de données dans le rapport.
