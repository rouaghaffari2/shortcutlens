# ShortcutLens — Audit des raccourcis visuels

Mini-projet de deep learning : tester si un classifieur de lésions cutanées exploite un **marqueur coloré artificiel** plutôt que les seules caractéristiques visuelles pertinentes.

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
│   └── analyze_shortcuts.py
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
5. **Analyser les raccourcis** : sélectionner **3 = les deux analyses**, pour les changements de prédiction et le score de variation totale (TV).
6. **Vérifier les fichiers disponibles** : contrôle de présence des principales sorties.

**Ne pas refaire l'étape 1 après l'entraînement** : un changement de splits/manifeste rendrait les caches et modèles incompatibles.

Toutes les sorties calculées sont dans `outputs/` et les embeddings en cache sous `data/feature_cache/`. Le programme peut être relancé sans effacer ces fichiers.

## 4. Évaluation finale indépendante — uniquement après validation

**Ne lancer cette étape qu'une fois tous les choix figés**, jamais pour rechercher le meilleur modèle ou ajuster un seuil.

Le menu propose **7. TEST FINAL indépendant**. Il :

- vérifie que les **848 images de test** sont dans des groupes de lésions séparés des images train/val ;
- vérifie la présence des modèles logistiques et des résultats de validation ;
- enregistre des **empreintes SHA-256** du manifeste, des modèles et des signaux de validation dans `outputs/final_protocol.json`, avant toute prédiction sur test ;
- exige de taper exactement **TEST FINAL** ;
- évalue **sans réentraînement** les classifieurs sauvegardés sur les images de test propres, avec marqueur correct et avec marqueur incorrect ; crée `outputs/dinov2/results_full_test.json` et les matrices ;
- calcule les interventions sur test sans entraîner les classifieurs ;
- **entraîne uniquement le détecteur sur la validation**, choisit ses seuils sur validation puis calcule ses AUROC, AUPRC et F1 sur test ; crée `outputs/detection/results_synthetique_test_full.json`.

Une sortie de test déjà complète **n'est pas recalculée**. Si une phase est interrompue, on peut reprendre par l'option 7 sans refaire les phases terminées, à condition que les empreintes des éléments figés soient inchangées.

Les fonctions de test des modules individuels requièrent elles aussi une confirmation. **Ne pas utiliser les performances du test pour refaire les choix de modèles, de paramètres ou de seuils.**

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
- Un logiciel médical ne peut pas être validé à partir de ces résultats de projet pédagogique.

## 7. Organisation du code

```text
scripts/prepare_data.py        # Base ISIC, splits, marqueurs
scripts/train_dinov2.py        # Embeddings DINOv2, entraînement, classification
scripts/interventions.py       # Manipulations contrefactuelles, signaux
scripts/detector.py            # Détecteur, validation croisée, test
scripts/analyze_shortcuts.py   # Audit, statistiques et figures
shortcutlens.py                # Interface principale
```

Les données originales, caches, environnements et modèles lourds doivent rester locaux ; ne pas les ajouter à GitHub. Les modules scientifiques peuvent toujours s'utiliser séparément, mais le **menu est la méthode recommandée**.

**Licence / source des données :** respecter les conditions d'utilisation d'ISIC 2019 et citer ce jeu de données dans le rapport.
