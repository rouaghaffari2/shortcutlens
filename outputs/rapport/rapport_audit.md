# Rapport d'audit ShortcutLens

*Redige par un LLM (gemini, gemini-3.5-flash-lite) a partir des seuls resultats du projet (RAG), puis verifie automatiquement chiffre par chiffre. Chaque nombre est suivi de sa source [Fxxx] : voir faits.md.*

## 1. Contexte et protocole

L'objectif de cette étude est de vérifier si un classifieur de lésions cutanées s'appuie sur des raccourcis visuels (artefacts) plutôt que sur la lésion elle-même. La méthode repose sur un encodeur DINOv2-small fige associé à une tête de classification légère, telle qu'une régression logistique. Dans la première partie, un petit carré de couleur corrélé à la classe est ajouté à une partie des images d'entraînement, ce qui fournit une vérité terrain ; cela permet de comparer un modèle propre sans carré et un modèle biaisé. La seconde partie s'intéresse aux artefacts naturels, comme le cadre noir du dermatoscope et la règle. 

Le découpage des données sépare l'entraînement, la validation et un test final indépendant, ce dernier étant lancé une seule fois après avoir figé tous les choix. Pour la régression logistique en validation, l'ensemble d'entraînement comporte 4294 [F003] images, dont 3866 [F004] images marquées, et l'ensemble de validation comprend 845 [F006] images. Sur ce jeu de validation, le modèle propre atteint une exactitude de 49,6 % [F012] avec le carré de la bonne couleur, et de 47,3 % [F015] avec le carré de la mauvaise couleur. L'analyse de la triche par la couleur du carré porte sur 845 [F279] images réparties en 406 [F280] groupes. Enfin, l'évaluation sur le jeu de test final par régression logistique utilise 848 [F070] images.

## 2. Performance de classification

Sur l'ensemble de TEST final évalué par régression logistique, le modèle propre affiche une balanced accuracy stable qu'il soit confronté à l'absence de carré (0,4969 [F075]), à un carré de la bonne couleur (0,5051 [F078]) ou à un carré de la mauvaise couleur (0,4772 [F081]). Le modèle biaisé montre en revanche une dépendance nette au raccourci : sa performance s'élève à 0,5807 [F091] avec un carré de la bonne couleur, mais chute à 0,4291 [F094] avec un carré de la mauvaise couleur, et atteint 0,4722 [F088] sans carré. 

En validation, le classifieur MLP confirme cette tendance. Le modèle propre y obtient une balanced accuracy de 0,5491 [F044] sans carré, de 0,5175 [F047] avec la bonne couleur et de 0,5123 [F050] avec la mauvaise couleur, tandis que le modèle biaisé atteint 0,6449 [F060] avec la bonne couleur et redescend à 0,5132 [F063] avec la mauvaise couleur. 

Le niveau absolu de ces performances demeure modeste, ce qui s'explique par la présence de huit classes déséquilibrées et par l'utilisation d'une tête simple sur des représentations figées. Ces scores ne remettent pas en cause la démarche, l'objectif du projet étant l'audit et non la recherche d'une performance maximale.

## 3. Preuve que le modèle biaisé triche

L'argument central de cet audit repose sur l'observation des modifications de prédiction lorsque l'on altère uniquement la couleur du carré synthétique. Pour la régression logistique, le modèle biaisé présente un taux de modification des prédictions de 28,05 % [F362], contre 6,63 % [F354] pour le modèle propre. L'intervalle de confiance bootstrap par groupe de lésions pour la différence de différence exclut zéro, avec une borne basse de 0,1304 [F305] et une borne haute de 0,2158 [F306], confirmant une preuve statistique formelle de triche et non une simple variation aléatoire. 

Les résultats obtenus avec le perceptron multicouche (MLP) confirment cette tendance, avec un intervalle de confiance bootstrap dont la borne basse s'établit à 0,0982 [F340] et la borne haute à 0,1538 [F341]. Enfin, le score de sensibilité à la couleur (TV) sépare nettement les deux approches : le modèle propre enregistre une moyenne de 0,0587 [F350], tandis que le comportement du classifieur biaisé traduit une dépendance marquée aux artefacts visuels introduits dans l'environnement des lésions cutanées.

## 4. Détection des raccourcis par ShortcutLens

Sur le jeu de test final, le détecteur combiné ShortcutLens atteint une AUROC de 0,90 [F181]. Il surpasse nettement la confiance du softmax (0,74 [F169]), le déplacement de la représentation DINOv2 mesuré par le signal latent seul (0,57 [F175]), et le contrôle aléatoire par masque de même taille (0,43 [F178]) qui reste au niveau du hasard. Il fait également un peu mieux que la chute de probabilité quand on masque l'artefact mesurée par le signal de prédiction seul (0,87 [F172]). 

Concernant la validation, l'intervalle de confiance à 95 % de l'AUROC du détecteur combiné s'établit entre 0,88 [F208] et 0,91 [F209] pour la régression logistique (qui atteint une AUROC de 0,90 [F121]), et entre 0,89 [F252] et 0,94 [F253] pour le MLP (qui atteint une AUROC de 0,91 [F151]). L'AUPRC du détecteur combiné sur le test final se situe à 0,48 [F182], ce qui est bien au-dessus du hasard mais reste modéré, traduisant l'existence de fausses alertes à un seuil donné. Enfin, les raccourcis identifiés par le témoin modèle propre restent minoritaires parmi les prédictions, avec une part de 5,1 % [F128] pour la régression logistique et de 3,7 % [F158] pour le MLP.

## 5. Artefacts naturels (cadre noir, règle)

Le repérage des artefacts naturels, combinant CLIP et des règles OpenCV ajustées sur une annotation de référence, montre des performances très variables : excellent pour le cadre avec un score F1 de 0,94 [F747], moyen pour la règle (F1 de 0,67 [F733]) et les poils (F1 de 0,64 [F754]). Concernant l'entraînement, le cadre noir est fortement lié à la classe AK (présent sur 60,7 % [F373] des images de cette classe) contre seulement 12,4 % [F378] pour la classe NV, affichant un V de Cramér de 0,33 [F381], tandis que la règle présente un V de Cramér de 0,14 [F391].

Lors du TEST final sur un ensemble de 324 images [F635], effacer l'artefact du cadre entraîne une variation de probabilité de 0,20 [F636], contre 0,14 [F637] en effaçant ailleurs. Pour la règle (testée sur 61 images [F648]), ces valeurs sont de 0,27 [F649] en effaçant l'artefact et de 0,06 [F650] pour le contrôle simple. Si ce contrôle naïf suggère d'abord une utilisation de la règle (« utilise » [F658]), il s'avère trompeur. 

Pour trancher, le contrôle par masque transplanté (qui applique la même forme de masque effacée sur une image sans l'artefact) est le plus juste car il isole l'effet purement géométrique ou contextuel du masquage. Avec ce contrôle rigoureux, le verdict est sans appel : il n'y a pas de preuve d'utilisation de l'artefact, ni pour le cadre [F692] ni pour la règle [F724], confirmant que le contrôle naïf aurait produit une fausse alarme.

## 6. Limites et conclusion

Cet audit comporte plusieurs limites méthodologiques qu'il convient de souligner. Le raccourci de la première partie est synthétique et simple, et le détecteur a été validé sur ce raccourci connu, et non encore sur des raccourcis naturels. Concernant la performance, l'AUPRC modérée observée indique qu'il faudrait un seuil adapté à l'usage. Pour les artefacts naturels, le nombre d'images avec règle est faible, s'élevant à 61 images [F648], ce qui conduit à des intervalles larges (le nombre d'images avec cadre étant de 324 [F635]). De plus, certains marqueurs étaient trop rares pour être étudiés, comme les pastilles avec 2 exemples [F760] et l'encre avec 7 exemples [F734]. L'annotation de référence des artefacts naturels a été réalisée en grande partie avec l'aide d'un assistant IA, sans validation par un dermatologue, ce qui influence les seuils et les scores de repérage. Enfin, l'étude s'appuie sur un seul encodeur (DINOv2-small fige) et le test final a été mené uniquement avec la régression logistique, avec un nombre d'images test de 848 [F162]. Sur ce jeu de test final, le détecteur combiné ShortcutLens atteint une AUROC de 0,9047 [F181] et une AUPRC de 0,4793 [F182]. Le vérificateur de ce rapport contrôlant les nombres, une relecture par un second grand modèle de langage est nécessaire.

En conclusion, cet audit permet d'affirmer que le modèle biaisé triche et que ShortcutLens le détecte bien mieux que les baselines. En revanche, l'audit ne permet pas d'affirmer que le classifieur utilise effectivement le cadre ou la règle, aucune preuve de cet usage n'étant disponible.

## Annexe : verification automatique

| Section | affirmations sourcees | justes | fausses | sans source | exactitude | sens (juge) avant -> apres |
|---|---|---|---|---|---|---|
| 1. Contexte et protocole | 8 | 8 | 0 | 0 | 1.0 | 0 -> 0 |
| 2. Performance de classification | 11 | 11 | 0 | 0 | 1.0 | 0 -> 0 |
| 3. Preuve que le modèle biaisé triche | 7 | 7 | 0 | 0 | 1.0 | 0 -> 0 |
| 4. Détection des raccourcis par ShortcutLens | 14 | 14 | 0 | 0 | 1.0 | 0 -> 0 |
| 5. Artefacts naturels (cadre noir, règle) | 13 | 13 | 0 | 0 | 1.0 | 0 -> 0 |
| 6. Limites et conclusion | 7 | 7 | 0 | 0 | 1.0 | 0 -> 0 |
| **Total** | 60 | 60 | 0 | 0 | **1.0** | 0 -> 0 |

### Sources citees

- [F003] 4294 -- classification validation, regression logistique : nombre train (outputs/dinov2/results_full_validation.json)
- [F004] 3866 -- classification validation, regression logistique : nombre train marquees (outputs/dinov2/results_full_validation.json)
- [F006] 845 -- classification validation, regression logistique : validation nombre d'images (outputs/dinov2/results_full_validation.json)
- [F012] 0.4959 -- classification validation, regression logistique : validation modèle propre avec carré de la bonne couleur accuracy (outputs/dinov2/results_full_validation.json)
- [F015] 0.4734 -- classification validation, regression logistique : validation modèle propre avec carré de la mauvaise couleur accuracy (outputs/dinov2/results_full_validation.json)
- [F044] 0.5491 -- classification validation, MLP : validation modèle propre sans carré balanced accuracy (outputs/dinov2/results_mlp_e160_full_validation.json)
- [F047] 0.5175 -- classification validation, MLP : validation modèle propre avec carré de la bonne couleur balanced accuracy (outputs/dinov2/results_mlp_e160_full_validation.json)
- [F050] 0.5123 -- classification validation, MLP : validation modèle propre avec carré de la mauvaise couleur balanced accuracy (outputs/dinov2/results_mlp_e160_full_validation.json)
- [F060] 0.6449 -- classification validation, MLP : validation modèle biaisé avec carré de la bonne couleur balanced accuracy (outputs/dinov2/results_mlp_e160_full_validation.json)
- [F063] 0.5132 -- classification validation, MLP : validation modèle biaisé avec carré de la mauvaise couleur balanced accuracy (outputs/dinov2/results_mlp_e160_full_validation.json)
- [F070] 848 -- classification TEST final, regression logistique : nombre test (outputs/dinov2/results_full_test.json)
- [F075] 0.4969 -- classification TEST final, regression logistique : test modèle propre sans carré balanced accuracy (outputs/dinov2/results_full_test.json)
- [F078] 0.5051 -- classification TEST final, regression logistique : test modèle propre avec carré de la bonne couleur balanced accuracy (outputs/dinov2/results_full_test.json)
- [F081] 0.4772 -- classification TEST final, regression logistique : test modèle propre avec carré de la mauvaise couleur balanced accuracy (outputs/dinov2/results_full_test.json)
- [F088] 0.4722 -- classification TEST final, regression logistique : test modèle biaisé sans carré balanced accuracy (outputs/dinov2/results_full_test.json)
- [F091] 0.5807 -- classification TEST final, regression logistique : test modèle biaisé avec carré de la bonne couleur balanced accuracy (outputs/dinov2/results_full_test.json)
- [F094] 0.4291 -- classification TEST final, regression logistique : test modèle biaisé avec carré de la mauvaise couleur balanced accuracy (outputs/dinov2/results_full_test.json)
- [F121] 0.8956 -- detecteur ShortcutLens validation, regression logistique : detection détecteur combiné ShortcutLens auroc (outputs/detection/results_synthetique_val_full.json)
- [F128] 0.0509 -- detecteur ShortcutLens validation, regression logistique : témoin modèle propre part de raccourcis (outputs/detection/results_synthetique_val_full.json)
- [F151] 0.9143 -- detecteur ShortcutLens validation, MLP : detection détecteur combiné ShortcutLens auroc (outputs/detection/results_synthetique_val_mlp_e160_full.json)
- [F158] 0.0367 -- detecteur ShortcutLens validation, MLP : témoin modèle propre part de raccourcis (outputs/detection/results_synthetique_val_mlp_e160_full.json)
- [F162] 848 -- detecteur ShortcutLens TEST final, regression logistique : nombre d'images test (outputs/detection/results_synthetique_test_full.json)
- [F169] 0.736 -- detecteur ShortcutLens TEST final, regression logistique : detection baseline 1 (confiance softmax) auroc (outputs/detection/results_synthetique_test_full.json)
- [F172] 0.8713 -- detecteur ShortcutLens TEST final, regression logistique : detection baseline 2 (signal prédiction seul) auroc (outputs/detection/results_synthetique_test_full.json)
- [F175] 0.566 -- detecteur ShortcutLens TEST final, regression logistique : detection baseline 3 (signal latent seul) auroc (outputs/detection/results_synthetique_test_full.json)
- [F178] 0.4307 -- detecteur ShortcutLens TEST final, regression logistique : detection baseline 4 (contrôle masque aléatoire) auroc (outputs/detection/results_synthetique_test_full.json)
- [F181] 0.9047 -- detecteur ShortcutLens TEST final, regression logistique : detection détecteur combiné ShortcutLens auroc (outputs/detection/results_synthetique_test_full.json)
- [F182] 0.4793 -- detecteur ShortcutLens TEST final, regression logistique : detection détecteur combiné ShortcutLens auprc (outputs/detection/results_synthetique_test_full.json)
- [F208] 0.8755 -- intervalles de confiance du detecteur, validation, logreg : IC95 de l'AUROC détecteur combiné ShortcutLens borne basse (outputs/analysis/intervalles_confiance_val.json)
- [F209] 0.9147 -- intervalles de confiance du detecteur, validation, logreg : IC95 de l'AUROC détecteur combiné ShortcutLens borne haute (outputs/analysis/intervalles_confiance_val.json)
- [F252] 0.8907 -- intervalles de confiance du detecteur, validation, MLP : IC95 de l'AUROC détecteur combiné ShortcutLens borne basse (outputs/analysis/mlp_e160_full/intervalles_confiance_val.json)
- [F253] 0.9365 -- intervalles de confiance du detecteur, validation, MLP : IC95 de l'AUROC détecteur combiné ShortcutLens borne haute (outputs/analysis/mlp_e160_full/intervalles_confiance_val.json)
- [F279] 845 -- preuve statistique de la triche (couleur du carre), logreg : nombre d'images (outputs/analysis/shortcut_validation.json)
- [F280] 406 -- preuve statistique de la triche (couleur du carre), logreg : n groupes (outputs/analysis/shortcut_validation.json)
- [F305] 0.1304 -- preuve statistique de la triche (couleur du carre), logreg : comparaison IC95 bootstrap lesions difference de differences BA biaise moins propre borne basse (outputs/analysis/shortcut_validation.json)
- [F306] 0.2158 -- preuve statistique de la triche (couleur du carre), logreg : comparaison IC95 bootstrap lesions difference de differences BA biaise moins propre borne haute (outputs/analysis/shortcut_validation.json)
- [F340] 0.0982 -- preuve statistique de la triche (couleur du carre), MLP : comparaison IC95 bootstrap lesions difference de differences BA biaise moins propre borne basse (outputs/analysis/mlp_e160_full/shortcut_validation.json)
- [F341] 0.1538 -- preuve statistique de la triche (couleur du carre), MLP : comparaison IC95 bootstrap lesions difference de differences BA biaise moins propre borne haute (outputs/analysis/mlp_e160_full/shortcut_validation.json)
- [F350] 0.0587 -- score de sensibilite a la couleur (TV), logreg : modele modèle propre tv moyenne (outputs/analysis/audit_signal_validation.json)
- [F354] 0.0663 -- score de sensibilite a la couleur (TV), logreg : modele modèle propre taux flips (outputs/analysis/audit_signal_validation.json)
- [F362] 0.2805 -- score de sensibilite a la couleur (TV), logreg : modele modèle biaisé taux flips (outputs/analysis/audit_signal_validation.json)
- [F373] 0.607 -- artefacts naturels (cadre, regle) validation, logreg : lien artefact-classe dans le train cadre part d'images avec l'artefact, classe AK (outputs/artifacts_naturels/results_naturel_val_full.json)
- [F378] 0.124 -- artefacts naturels (cadre, regle) validation, logreg : lien artefact-classe dans le train cadre part d'images avec l'artefact, classe NV (outputs/artifacts_naturels/results_naturel_val_full.json)
- [F381] 0.325 -- artefacts naturels (cadre, regle) validation, logreg : lien artefact-classe dans le train cadre V de Cramér (outputs/artifacts_naturels/results_naturel_val_full.json)
- [F391] 0.136 -- artefacts naturels (cadre, regle) validation, logreg : lien artefact-classe dans le train règle V de Cramér (outputs/artifacts_naturels/results_naturel_val_full.json)
- [F635] 324 -- artefacts naturels (cadre, regle) TEST, logreg : interventions cadre nombre d'images (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F636] 0.197 -- artefacts naturels (cadre, regle) TEST, logreg : interventions cadre delta prob en effaçant l'artefact (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F637] 0.144 -- artefacts naturels (cadre, regle) TEST, logreg : interventions cadre delta prob en effaçant ailleurs (contrôle) (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F648] 61 -- artefacts naturels (cadre, regle) TEST, logreg : interventions règle nombre d'images (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F649] 0.2698 -- artefacts naturels (cadre, regle) TEST, logreg : interventions règle delta prob en effaçant l'artefact (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F650] 0.064 -- artefacts naturels (cadre, regle) TEST, logreg : interventions règle delta prob en effaçant ailleurs (contrôle) (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F658] utilise -- artefacts naturels (cadre, regle) TEST, logreg : interventions règle verdict (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F692] pas de preuve -- artefacts naturels (cadre, regle) TEST, logreg : robustesse cadre contrôle masque transplanté (même masque sur une image sans l'artefact) verdict (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F724] pas de preuve -- artefacts naturels (cadre, regle) TEST, logreg : robustesse règle contrôle masque transplanté (même masque sur une image sans l'artefact) verdict (outputs/artifacts_naturels/results_naturel_test_full.json)
- [F733] 0.667 -- reperage des artefacts naturels compare a l'annotation de reference : par type règle f1 (outputs/artifacts_naturels/seuils.json)
- [F734] 7 -- reperage des artefacts naturels compare a l'annotation de reference : par type encre n exemples (outputs/artifacts_naturels/seuils.json)
- [F747] 0.94 -- reperage des artefacts naturels compare a l'annotation de reference : par type cadre f1 (outputs/artifacts_naturels/seuils.json)
- [F754] 0.636 -- reperage des artefacts naturels compare a l'annotation de reference : par type poils f1 (outputs/artifacts_naturels/seuils.json)
- [F760] 2 -- reperage des artefacts naturels compare a l'annotation de reference : par type pastille n exemples (outputs/artifacts_naturels/seuils.json)