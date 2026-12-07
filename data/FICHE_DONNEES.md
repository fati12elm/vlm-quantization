# Fiche des données — Flickr8k

## 1. Identification du dataset

| Champ | Valeur |
|---|---|
| Nom | Flickr8k |
| Source | Hugging Face — jxie/flickr8k |
| Dataset original | University of Illinois at Urbana-Champaign |
| Taille du corpus distribué | 8 000 images |
| Split utilisé | test |
| Modalité | Image et texte |
| Langue des légendes | Anglais |
| Usage | Recherche et évaluation académique |

Source :
https://huggingface.co/datasets/jxie/flickr8k

## 2. Constitution du sous-ensemble

| Paramètre | Valeur |
|---|---|
| Nombre d'images | 500 |
| Méthode | Échantillonnage aléatoire sans remplacement |
| Graine aléatoire | 42 |
| Légendes par image | 5 |
| Nombre total de légendes | 2 500 |
| Identifiants | 0 à 499 |
| Script de préparation | src/data.py |
| Configuration | configs/config.yaml |
| Manifeste | data/subset/manifest.csv |

Les mêmes images sont utilisées pour toutes les
configurations expérimentales MLX et Hugging Face.

## 3. Prétraitement

- Conversion des images en RGB.
- Redimensionnement avec conservation des proportions.
- Dimension maximale configurée : 512 pixels.
- Absence d'agrandissement des images plus petites.
- Enregistrement au format JPEG.
- Qualité de compression JPEG : 92.
- Association de cinq légendes humaines à chaque image.
- Séparation des références dans le CSV par " ||| ".

## 4. Statistiques observées

| Indicateur | Valeur |
|---|---:|
| Nombre d'images | 500 |
| Nombre de légendes | 2 500 |
| Largeur minimale | 244 px |
| Largeur maximale | 500 px |
| Largeur moyenne | 453,15 px |
| Hauteur minimale | 166 px |
| Hauteur maximale | 500 px |
| Hauteur moyenne | 399,68 px |
| Taille moyenne des images | 73,19 Kio |
| Taille totale des images | 35,74 Mio |
| Longueur moyenne des légendes | 11,84 mots |
| Longueur médiane | 11 mots |
| Longueur minimale | 2 mots |
| Longueur maximale | 34 mots |

## 5. Contrôle de qualité

Les vérifications réalisées dans le notebook
01_donnees.ipynb ont confirmé :

- 500 identifiants uniques.
- 500 images vérifiées.
- Aucune image manquante.
- Aucune image corrompue détectée.
- Aucune référence invalide.
- Exactement cinq légendes par image.

Résultat : intégrité du sous-ensemble validée.

## 6. Jeu d'évaluation VLM as a Judge — Option B

Le jeu d'évaluation comprend :

- 100 images.
- 100 bonnes légendes.
- 100 mauvaises légendes.
- 200 couples image-légende.

Fichier : data/subset/judge_set.csv

Les modèles attribuent une note comprise entre 1 et 5
à chaque couple image-légende.

Les évaluations humaines serviront de référence pour
calculer la corrélation de Spearman.

L'évaluation humaine est prévue mais n'est pas encore
finalisée à ce stade du projet.

## 7. Utilisation expérimentale

Modèles étudiés :

- SmolVLM-500M-Instruct.
- Qwen2-VL-2B-Instruct.

Configurations :

- FP16, précision de référence.
- Quantification 8 bits.
- Quantification 4 bits.

Environnements :

- Apple Silicon avec MLX.
- NVIDIA Tesla T4 avec Hugging Face et bitsandbytes.

Les données sont utilisées uniquement pour l'inférence
et l'évaluation des modèles.

Aucun entraînement ni fine-tuning n'est réalisé dans
le protocole expérimental principal.

## 8. Licence et conditions d'utilisation

La fiche Hugging Face jxie/flickr8k ne fournit pas
de licence explicite suffisamment documentée.

Les conditions historiques du corpus Flickr8k
prévoient un usage éducatif et scientifique
à des fins non commerciales.

Les photographies proviennent de Flickr et restent
soumises aux droits de leurs auteurs ainsi qu'aux
conditions applicables de Flickr.

Par conséquent, dans ce projet :

- L'utilisation est strictement académique.
- Aucun usage commercial n'est prévu.
- Aucune licence libre générale n'est supposée.
- Les images originales ne sont pas redistribuées.
- Les données contenant des images de personnes
  ne sont pas publiées sur GitHub.
- Les illustrations et sorties de notebooks contenant
  ces images doivent être vérifiées avant publication.
- Les droits des auteurs sont respectés.

Sources consultées :

- https://huggingface.co/datasets/jxie/flickr8k
- https://github.com/jbrownlee/Datasets/blob/master/Flickr8k_Dataset.names
- https://github.com/rpeloff/Flickr8k

## 9. Considérations éthiques et limites

Le dataset contient notamment des photographies
de personnes, d'enfants, d'animaux et de scènes
de la vie quotidienne.

Les modèles peuvent produire des descriptions
inexactes, des omissions ou des hallucinations.

Les données et les résultats ne doivent pas être
utilisés pour identifier des personnes ni inférer
des caractéristiques personnelles sensibles.

Le sous-ensemble de 500 images ne représente pas
nécessairement toutes les situations visuelles.

Les légendes humaines peuvent présenter des biais
ou des différences d'interprétation.

Les résultats expérimentaux ne doivent donc pas
être généralisés à tous les jeux de données.

## 10. Reproductibilité

Le script original de préparation est :

    python -m src.data --n 500

La préparation utilise une graine aléatoire fixe
de 42 et les paramètres de configs/config.yaml.

La reproduction exacte dépend également de la
version du dataset source et des bibliothèques.

Pour préserver les expériences déjà réalisées,
le notebook 01 utilise load_manifest() au lieu
de régénérer les données.

Les fichiers existants constituent la référence
du protocole expérimental.

## 11. Livrables statistiques

- results/dataset_image_statistics.csv
- results/dataset_summary.json
- results/figures_dataset/01_caption_lengths.png
- results/figures_dataset/02_image_sizes.png
- results/figures_dataset/03_image_dimensions.png
- results/figures_dataset/04_image_orientations.png

## 12. Référence bibliographique

Hodosh, M., Young, P., & Hockenmaier, J. (2013).
Framing Image Description as a Ranking Task:
Data, Models and Evaluation Metrics.
Journal of Artificial Intelligence Research,
47, 853–899.

---

Statut : fiche documentée et sous-ensemble validé.
