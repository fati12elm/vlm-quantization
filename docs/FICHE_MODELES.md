# Fiche des modèles

## 1. Présentation générale

Ce projet étudie l'impact de la quantification
sur les performances des modèles vision-langage
(Vision-Language Models, VLM).

Deux modèles préentraînés ont été sélectionnés
afin de comparer différents compromis entre
qualité, rapidité et consommation mémoire.

## 2. Identification des modèles

| Modèle | Identifiant Hugging Face | Taille nominale | Licence |
|---|---|---|---|
| SmolVLM-500M-Instruct | HuggingFaceTB/SmolVLM-500M-Instruct | ~0,5 milliard | Apache 2.0 |
| Qwen2-VL-2B-Instruct | Qwen/Qwen2-VL-2B-Instruct | ~2 milliards | Apache 2.0 |

### SmolVLM-500M-Instruct

- Développeur : Hugging Face.
- Modèle multimodal léger.
- Entrées : image et instruction textuelle.
- Sortie : texte.
- Adapté aux environnements disposant de ressources limitées.
- Encodeur visuel basé sur SigLIP.
- Décodeur textuel basé sur SmolLM2.

### Qwen2-VL-2B-Instruct

- Développeur : équipe Qwen.
- Modèle multimodal de la famille Qwen2-VL.
- Entrées : image et instruction textuelle.
- Sortie : texte.
- Gestion dynamique de la résolution des images.
- Encodage positionnel multimodal M-RoPE.

## 3. Tâches étudiées

### 3.1 Image Captioning

Génération automatique d'une légende en anglais
à partir d'une image.

L'évaluation est réalisée sur 500 images
issues du dataset Flickr8k, avec cinq légendes
de référence par image.

Les métriques utilisées sont :

- BLEU-4.
- ROUGE-L.
- CIDEr.
- Temps moyen d'inférence.
- Pic de mémoire mesuré.

### 3.2 VLM as a Judge — Option B

Évaluation automatique de la pertinence
d'une légende associée à une image.

Chaque modèle attribue une note de 1 à 5.

Le jeu d'évaluation contient :

- 100 couples image-légende de référence.
- 100 couples image-légende désassociés.
- 200 couples au total.
- 400 annotations humaines.
- Deux évaluateurs humains.

La corrélation de Spearman permet de comparer
les jugements automatiques à la moyenne
des annotations humaines.

## 4. Niveaux de précision

| Précision | Description |
|---|---|
| fp16 | Configuration de référence non quantifiée |
| 8bit | Quantification des poids sur 8 bits |
| 4bit | Quantification des poids sur 4 bits |

La configuration nommée fp16 représente
la référence expérimentale non quantifiée.

Le type numérique effectif peut dépendre
du modèle et du backend, notamment BF16.

La quantification vise à réduire la mémoire
nécessaire au stockage des poids et à améliorer
l'efficacité de l'inférence.

Une précision plus faible ne garantit toutefois
pas systématiquement une meilleure latence
ou une meilleure qualité.

## 5. Méthodes de quantification

### 5.1 MacBook Apple Silicon — MLX

- Backend : MLX.
- Bibliothèque : mlx-vlm.
- Accélération matérielle : Metal.
- Conversion locale avec mlx_vlm.convert.
- Modèles quantifiés sauvegardés dans models_mlx/.
- Précisions étudiées : fp16, 8bit et 4bit.

Les quatre variantes quantifiées sont :

- smolvlm-8bit.
- smolvlm-4bit.
- qwen2vl-8bit.
- qwen2vl-4bit.

### 5.2 GPU NVIDIA — Hugging Face

- Backend : Hugging Face Transformers.
- Bibliothèque de quantification : bitsandbytes.
- Framework : PyTorch.
- Accélération matérielle : CUDA.
- Environnements : Google Colab et Kaggle.
- GPU Tesla T4 utilisé pour les expériences Kaggle.

La quantification 8 bits utilise LLM.int8.
La quantification 4 bits utilise NF4.

### 5.3 Différences méthodologiques

Les méthodes de quantification MLX et
bitsandbytes ne sont pas identiques.

Les architectures matérielles, les kernels
de calcul et les mécanismes de gestion mémoire
sont également différents.

Les comparaisons entre les deux backends
doivent donc être interprétées avec prudence.

## 6. Configuration expérimentale

| Élément | Valeur |
|---|---|
| Nombre de modèles | 2 |
| Niveaux de précision | 3 |
| Backends | 2 |
| Configurations expérimentales | 12 |
| Tâches par configuration | 2 |
| Exécutions expérimentales | 24 |
| Images pour le captioning | 500 |
| Couples pour le jugement | 200 |
| Légendes générées | 6000 |
| Jugements automatiques | 2400 |
| Jugements valides | 2396 |
| Jugements invalides | 4 |
| Nombre total de prédictions | 8400 |

Aucun modèle n'a été fine-tuné.
Les expérimentations reposent exclusivement
sur l'inférence de modèles préentraînés.

## 7. Résultats — Image Captioning

### 7.1 Backend MLX

| Modèle | Précision | BLEU-4 | ROUGE-L | CIDEr | Temps (s/image) | Mémoire (Go) |
|---|---|---:|---:|---:|---:|---:|
| SmolVLM | fp16 | 0.1661 | 0.4625 | 0.5982 | 0.740 | 2.13 |
| SmolVLM | 8bit | 0.1631 | 0.4595 | 0.5772 | 0.674 | 1.73 |
| SmolVLM | 4bit | 0.1367 | 0.4453 | 0.5010 | 0.776 | 1.52 |
| Qwen2-VL | fp16 | 0.2258 | 0.5131 | 0.6910 | 1.088 | 5.21 |
| Qwen2-VL | 8bit | 0.2233 | 0.5110 | 0.6770 | 0.786 | 3.77 |
| Qwen2-VL | 4bit | 0.2381 | 0.5252 | 0.7907 | 0.592 | 2.99 |

### 7.2 Backend Hugging Face

| Modèle | Précision | BLEU-4 | ROUGE-L | CIDEr | Temps (s/image) | Mémoire (Go) |
|---|---|---:|---:|---:|---:|---:|
| SmolVLM | fp16 | 0.1687 | 0.4624 | 0.6050 | 1.301 | 1.47 |
| SmolVLM | 8bit | 0.1677 | 0.4633 | 0.6143 | 5.190 | 3.04 |
| SmolVLM | 4bit | 0.1481 | 0.4589 | 0.5409 | 2.699 | 2.86 |
| Qwen2-VL | fp16 | 0.2767 | 0.5488 | 0.8960 | 0.851 | 4.49 |
| Qwen2-VL | 8bit | 0.2776 | 0.5479 | 0.9051 | 3.808 | 2.76 |
| Qwen2-VL | 4bit | 0.3053 | 0.5714 | 1.0138 | 1.263 | 1.92 |

### 7.3 Analyse

Sur les 500 images étudiées, Qwen2-VL 4 bits
obtient le meilleur score CIDEr pour chacun
des deux backends.

Avec MLX, cette configuration présente
également une diminution importante
de la mémoire et du temps d'inférence
par rapport à sa référence fp16.

Pour SmolVLM, la quantification 4 bits
entraîne une dégradation des métriques
de génération de légendes.

La quantification ne garantit pas toujours
une accélération, notamment sur GPU NVIDIA.

Ces observations restent spécifiques
au protocole expérimental utilisé.

## 8. Résultats — VLM as a Judge

| Backend | Modèle | Précision | Bonne légende | Mauvaise légende | Écart |
|---|---|---|---:|---:|---:|
| MLX | SmolVLM | fp16 | 4.96 | 4.86 | 0.10 |
| MLX | SmolVLM | 8bit | 4.98 | 4.93 | 0.05 |
| MLX | SmolVLM | 4bit | 4.98 | 4.68 | 0.30 |
| MLX | Qwen2-VL | fp16 | 2.99 | 1.82 | 1.17 |
| MLX | Qwen2-VL | 8bit | 2.95 | 1.74 | 1.21 |
| MLX | Qwen2-VL | 4bit | 2.96 | 2.47 | 0.49 |
| HF | SmolVLM | fp16 | 4.98 | 4.88 | 0.10 |
| HF | SmolVLM | 8bit | 4.83 | 4.50 | 0.33 |
| HF | SmolVLM | 4bit | 5.00 | 5.00 | 0.00 |
| HF | Qwen2-VL | fp16 | 3.96 | 1.34 | 2.62 |
| HF | Qwen2-VL | 8bit | 3.97 | 1.26 | 2.71 |
| HF | Qwen2-VL | 4bit | 3.92 | 1.49 | 2.43 |

Qwen2-VL distingue davantage les légendes
de référence des légendes désassociées.

Le meilleur écart moyen de discrimination
est obtenu par Qwen2-VL 8 bits avec
le backend Hugging Face : 2.71 points.

SmolVLM présente une forte tendance
à attribuer des scores proches de 5,
même aux légendes incorrectes.

## 9. Comparaison avec les évaluateurs humains

| Indicateur | Résultat |
|---|---:|
| Nombre d'évaluateurs | 2 |
| Annotations humaines | 400 |
| Couples évalués | 200 |
| Accord exact | 47.5 % |
| Accord à un point près | 98.0 % |
| Spearman entre évaluateurs | 0.1671 |
| Kappa de Cohen pondéré | 0.1958 |
| Meilleur Spearman humain/VLM observé | 0.0357 |

Les corrélations entre les jugements
automatiques et les annotations humaines
sont proches de zéro.

Aucune corrélation calculable n'est
statistiquement significative au seuil
de 5 % selon les tests réalisés.

La corrélation de SmolVLM 4 bits avec
le backend Hugging Face est indéfinie,
car le modèle attribue systématiquement
la même note.

Les annotations humaines présentent
elles-mêmes des limites :

- Faible accord exact.
- Faible corrélation inter-évaluateurs.
- Notes concentrées entre 2 et 4.
- Faible séparation entre les catégories.
- Moyenne de 3.225 pour les légendes de référence.
- Moyenne de 3.260 pour les légendes désassociées.

Ces résultats ne permettent pas de considérer
les jugements automatiques comme des substituts
fiables à l'évaluation humaine.

## 10. Démonstration interactive

Une application Gradio permet de tester
les deux modèles et les trois précisions
avec le backend MLX.

Fonctionnalités :

- Chargement d'une image.
- Sélection du modèle.
- Sélection de la précision.
- Génération automatique d'une légende.
- Attribution d'un score à une légende.
- Affichage du temps d'inférence.

Les six configurations locales ont été
testées sur une même image.

Les 18 tests fonctionnels ont été exécutés
sans erreur technique.

Les captures sont disponibles dans :

demo/screenshots/

La vidéo finale est disponible localement :

demo/demo_video.mov

Commande de lancement :

    python demo/app.py

## 11. Limites et précautions

- Risque d'hallucinations dans les légendes.
- Erreurs possibles dans la reconnaissance des actions.
- Saturation des scores de SmolVLM.
- Faible corrélation avec les annotations humaines.
- Taille limitée du jeu d'évaluation.
- Variabilité des performances selon le matériel.
- Différences entre les méthodes de quantification.
- Influence de la longueur des textes générés sur la latence.
- Absence de fine-tuning spécifique.
- Comparaison temporelle influencée par les environnements
  Colab, Kaggle et MacBook.

Les pics mémoire MLX et PyTorch ne mesurent
pas exactement la même chose.

Le pic maximal de mémoire PyTorch allouée
observé est de 4.49 Go. Il ne représente pas
nécessairement la totalité de la mémoire GPU
utilisée par le processus.

Les modèles ne doivent pas être utilisés
comme systèmes autonomes de décision
dans des situations critiques.

La licence des modèles ne confère pas
automatiquement de droits de redistribution
sur les images utilisées.

## 12. Reproductibilité

Les expériences sont documentées dans :

- notebooks/01_donnees.ipynb
- notebooks/02_baseline.ipynb
- notebooks/03_modeles_quantifies.ipynb
- notebooks/04_evaluation.ipynb
- notebooks/05_demo.ipynb
- notebooks/06_kaggle_bitsandbytes.ipynb

Les dépendances Python locales sont
conservées dans requirements-lock.txt.

Les résultats expérimentaux sont disponibles
dans results/ et dans les sauvegardes
des expériences MLX et GPU.

## 13. Références officielles

### SmolVLM

https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct

### Qwen2-VL

https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct

### MLX-VLM

https://github.com/Blaizzy/mlx-vlm

### Bitsandbytes

https://github.com/bitsandbytes-foundation/bitsandbytes

### Hugging Face Transformers

https://huggingface.co/docs/transformers/

### Dataset Flickr8k

https://huggingface.co/datasets/jxie/flickr8k

