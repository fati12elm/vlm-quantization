# Répartition des tâches

## 1. Présentation du groupe

- El Mouhandiz Fatima Zahra
- Yacoubi Rayane
- Bahi Chama

**Établissement :** EMSI Rabat

**Classe :** C5 IA 2

**Encadrant :** Mohammed El Hassouni

**Matière :** Intelligence Artificielle Générative Visuelle

**Sujet :** Quantification des modèles Vision-Language (VLM)

**Option B :** VLM as a Judge et comparaison avec les évaluations humaines

## 2. Organisation et répartition du travail

| # | Tâche | Responsable(s) | Semaine | Statut |
|---|---|---|---|---|
| 1 | Création du dépôt, structure, README et .gitignore | El Mouhandiz Fatima Zahra | 1 | Terminé |
| 2 | Notebook 01 : préparation des données et fiche des données | El Mouhandiz Fatima Zahra | 1 | Terminé |
| 3 | Notebook 02 : baseline SmolVLM fp16 | Yacoubi Rayane | 1 | Terminé |
| 4 | Conversion 8/4 bits sur Mac avec MLX | El Mouhandiz Fatima Zahra | 2 | Terminé |
| 5 | Expérimentations Colab/Kaggle avec bitsandbytes | El Mouhandiz Fatima Zahra et Yacoubi Rayane | 2 | Terminé |
| 6 | Expérimentation du second modèle Qwen2-VL-2B | Bahi Chama | 2 | Terminé |
| 7 | Métriques, tableaux, graphiques et notebook 04 | El Mouhandiz Fatima Zahra et Bahi Chama | 3 | Terminé |
| 8 | Option B : notation humaine et corrélation de Spearman | Groupe | 3 | Terminé |
| 9 | Application Gradio, tests et vidéo de démonstration | El Mouhandiz Fatima Zahra | 4 | Terminé |
| 10 | Rapport de 6 à 8 pages | Groupe | 4 | Terminé |
| 11 | Soutenance de 10 minutes et diapositives | Groupe | 5 | Prévue ultérieurement |
| 12 | Documentation technique et réflexion éthique | Groupe | 4 | Terminé |

Les semaines correspondent au planning pédagogique initial.

## 3. Contributions principales

### El Mouhandiz Fatima Zahra

- Organisation de la structure du projet.
- Préparation et validation du dataset Flickr8k.
- Rédaction de la fiche des données.
- Configuration de l'environnement local MLX.
- Conversion des modèles en 8 et 4 bits.
- Participation aux expérimentations Colab et Kaggle.
- Analyse comparative des performances.
- Mise en place et validation de la démonstration Gradio.
- Réalisation des 18 tests fonctionnels.
- Enregistrement et montage de la vidéo finale.
- Finalisation du dépôt GitHub.

### Yacoubi Rayane

- Expérimentation du modèle SmolVLM.
- Réalisation de la baseline fp16.
- Participation aux expérimentations sur GPU NVIDIA.
- Utilisation de la bibliothèque bitsandbytes.
- Participation à la validation des résultats expérimentaux.
- Contribution à la documentation et aux livrables finaux.

### Bahi Chama

- Expérimentation du modèle Qwen2-VL-2B.
- Participation à l'évaluation des modèles.
- Analyse des métriques BLEU-4, ROUGE-L et CIDEr.
- Participation à la production des tableaux et graphiques.
- Contribution à l'interprétation des résultats.
- Contribution à la documentation et aux livrables finaux.

## 4. Travaux collectifs

Les travaux collectifs concernent :

- La définition du protocole expérimental.
- La comparaison des deux modèles vision-langage.
- L'analyse des effets de la quantification.
- L'organisation de l'évaluation humaine.
- L'interprétation des résultats de Spearman.
- La réflexion éthique.
- La préparation du rapport final.
- La préparation de la présentation orale, prévue ultérieurement.

## 5. Évaluation humaine

Le protocole expérimental repose sur deux évaluateurs
ayant chacun attribué une note à 200 couples image-légende.

Le jeu d'évaluation contient :

- 100 couples image-légende de référence.
- 100 couples image-légende désassociés.
- 200 annotations par évaluateur.
- 400 annotations humaines au total.

Les annotations ont été consolidées pour comparer
les jugements humains aux scores des modèles.

## 6. Résultats et livrables réalisés

| Livrable | Résultat |
|---|---|
| Dataset expérimental | 500 images |
| Modèles étudiés | 2 |
| Niveaux de précision | fp16, 8bit et 4bit |
| Backends | MLX et Hugging Face |
| Configurations expérimentales | 12 |
| Légendes générées | 6000 |
| Jugements automatiques | 2400 |
| Annotations humaines | 400 |
| Prédictions automatiques totales | 8400 |
| Notebooks exécutés | 6 |
| Tests fonctionnels Gradio | 18 |
| Captures de démonstration | 18 |
| Vidéo finale | demo/demo_video.mov |
| Fiche des données | Terminée |
| Fiche des modèles | Terminée |
| Réflexion éthique | Terminée |
| Rapport scientifique final | 8 pages, PDF local |
| Issues GitHub restantes | 11 clôturées, 0 ouverte |

## 7. Suivi du projet sur GitHub

Les tâches principales doivent être reportées
dans les issues GitHub afin de faciliter :

- Le suivi des contributions.
- L'organisation du travail.
- La traçabilité des modifications.
- La validation progressive des livrables.
- La reproductibilité des expérimentations.

### Bilan du suivi

Les 11 issues restantes sont toutes clôturées.
L'issue relative à la présentation a été supprimée,
celle-ci étant prévue ultérieurement.

Les semaines indiquées correspondent au planning
pédagogique initial et non aux dates de création
des commits et des issues.

## 8. Derniers livrables

- [x] Finalisation du README.md.
- [x] Vérification du fichier .gitignore.
- [x] Vérification finale de la structure du projet.
- [x] Synchronisation du dépôt GitHub privé.
- [x] Rapport scientifique final de 8 pages.
- Présentation de soutenance : prévue ultérieurement.
- Répétition orale : prévue à l'approche de la soutenance.

