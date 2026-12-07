# Projet 7 — VLMs légers : légender ou juger des images, avec quantification

![Python](https://img.shields.io/badge/Python-3.11-blue)
![MLX](https://img.shields.io/badge/Backend-MLX-purple)
![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![CUDA](https://img.shields.io/badge/GPU-NVIDIA-green)
![Gradio](https://img.shields.io/badge/Demo-Gradio-orange)
![EMSI](https://img.shields.io/badge/Academic_Project-EMSI-darkgreen)


## Accès aux notebooks et aux résultats sur GitHub

| Dossier | Contenu |
|---|---|
| [notebooks_public/](notebooks_public/) | Sept notebooks sans sorties d'exécution |
| [results_public/](results_public/) | 16 CSV, 5 JSON et 29 graphiques statistiques |
| [src/](src/) | Code source Python |
| [docs/](docs/) | Documentation technique |
| [demo/](demo/) | Application Gradio |

Les notebooks exécutés originaux, les images,
les poids des modèles, les annotations individuelles,
les captures et la vidéo restent conservés localement.

Les résultats statistiques agrégés permettent
de consulter les performances sans relancer
les expérimentations.

La reproduction complète nécessite de reconstituer
les données et les prédictions expérimentales.

---

## 1. Informations académiques

| Information | Détail |
|---|---|
| Établissement | EMSI Rabat |
| Filière | Ingénierie Informatique et Réseaux |
| Spécialité | Intelligence Artificielle et Science des Données |
| Classe | C5 IA 2 |
| Matière | Intelligence Artificielle Générative Visuelle |
| Année universitaire | 2026-2027 |
| Sujet | Projet 7 — Quantification des VLMs |
| Option principale | Option B — VLM as a Judge |
| Encadrant | Mohammed El Hassouni |

### Réalisé par

- **El Mouhandiz Fatima Zahra**
- **Yacoubi Rayane**
- **Bahi Chama**

---

## 2. Présentation du projet

Ce projet étudie les performances des modèles
vision-langage légers (Vision-Language Models, VLMs)
dans différentes configurations de quantification.

L'objectif est de comparer deux modèles préentraînés
en précision de référence, 8 bits et 4 bits, afin
d'analyser les compromis entre qualité des résultats,
temps d'inférence et consommation mémoire.

Les expérimentations sont réalisées sur un sous-ensemble
de Flickr8k composé de 500 images.

Deux tâches principales sont étudiées :

- **Image Captioning** : génération automatique de légendes.
- **VLM as a Judge** : évaluation automatique de la pertinence
  des légendes et comparaison avec les jugements humains.

L'option B constitue l'axe principal du projet.

L'option A, relative à la génération de légendes
pour préparer des données destinées à une LoRA,
reste disponible comme extension via
`src/caption_folder.py`.

Aucun fine-tuning n'a été réalisé dans cette étude.

## 3. Objectifs

- Comparer deux modèles vision-langage légers.
- Étudier trois niveaux de précision.
- Mesurer l'impact de la quantification.
- Évaluer la qualité des légendes générées.
- Comparer les performances sur Mac et GPU NVIDIA.
- Mesurer la fiabilité des VLMs comme juges automatiques.
- Comparer les scores des modèles aux annotations humaines.
- Développer une démonstration interactive avec Gradio.
- Documenter les résultats et les limites expérimentales.

## 4. Modèles étudiés

| Modèle | Identifiant Hugging Face | Taille nominale |
|---|---|---|
| SmolVLM-500M-Instruct | HuggingFaceTB/SmolVLM-500M-Instruct | ~500M |
| Qwen2-VL-2B-Instruct | Qwen/Qwen2-VL-2B-Instruct | ~2B |

Chaque modèle est évalué dans trois configurations :

| Précision | Description |
|---|---|
| fp16 | Configuration de référence non quantifiée |
| 8bit | Quantification sur 8 bits |
| 4bit | Quantification sur 4 bits |

Le nom fp16 désigne la configuration de référence
du protocole. Le type numérique effectif peut varier
selon le modèle et le backend, notamment BF16.

## 5. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python 3.11 | Langage principal |
| MLX | Inférence sur Apple Silicon |
| mlx-vlm | Chargement et conversion des VLMs |
| Metal | Accélération matérielle sur Mac |
| Transformers | Chargement des modèles Hugging Face |
| PyTorch | Inférence sur GPU NVIDIA |
| Bitsandbytes | Quantification 8 et 4 bits |
| CUDA | Accélération GPU |
| Pandas | Manipulation des résultats |
| NumPy | Calcul numérique |
| SciPy | Corrélation de Spearman |
| Scikit-learn | Analyse de l'accord humain |
| Pycocoevalcap | Métriques de captioning |
| Matplotlib | Visualisation des résultats |
| Gradio | Interface interactive |
| Jupyter Notebook | Expérimentations |
| VS Code | Développement local |
| Google Colab | Expérimentations GPU |
| Kaggle | Expérimentations GPU |

## 6. Architecture du projet

```mermaid
flowchart TD
    A[Flickr8k] --> B[Préparation des données]
    B --> C[500 images et 2500 références]
    C --> D[SmolVLM 500M]
    C --> E[Qwen2-VL 2B]

    D --> F[FP16 / 8 bits / 4 bits]
    E --> F

    F --> G[Backend MLX - Mac]
    F --> H[Backend HF - GPU NVIDIA]

    G --> I[Image Captioning]
    H --> I
    G --> J[VLM as a Judge]
    H --> J

    I --> K[BLEU-4 / ROUGE-L / CIDEr]
    J --> L[Scores automatiques]
    M[400 annotations humaines] --> N[Spearman et accord humain]
    L --> N

    K --> O[Analyse comparative]
    N --> O

    O --> P[Tableaux et graphiques]
    O --> Q[Application Gradio]
    Q --> R[Vidéo de démonstration]
```

## 7. Dataset expérimental

Le dataset utilisé est Flickr8k, accessible
depuis Hugging Face.

Source :

https://huggingface.co/datasets/jxie/flickr8k

| Caractéristique | Valeur |
|---|---:|
| Images sélectionnées | 500 |
| Références par image | 5 |
| Nombre total de références | 2500 |
| Langue des légendes | Anglais |
| Graine aléatoire | 42 |
| Taille maximale des images | 512 x 512 |
| Format local | JPEG |
| Images uniques | 500 |

Le jeu de jugement contient 200 couples
image-légende, répartis en deux catégories :

- 100 couples associés à une légende de référence.
- 100 couples associés à une légende désassociée.

Une légende désassociée peut exceptionnellement
rester pertinente pour une autre image.

La fiche détaillée est disponible dans
[data/FICHE_DONNEES.md](data/FICHE_DONNEES.md).

Les images ne sont pas redistribuées dans le dépôt.

## 8. Environnements expérimentaux

### 8.1 Apple Silicon

- MacBook Air Apple Silicon.
- Mémoire unifiée : 16 Go.
- Backend MLX.
- Accélération Metal.
- Python 3.11.18.
- MLX 0.32.5.
- mlx-vlm 0.8.1.

Les modèles quantifiés sont obtenus par conversion
locale et conservés dans `models_mlx/`.

### 8.2 GPU NVIDIA

- Google Colab et Kaggle.
- GPU Tesla T4 pour les expériences Kaggle.
- Hugging Face Transformers.
- PyTorch et CUDA.
- Bitsandbytes LLM.int8 pour les variantes 8 bits.
- Bitsandbytes NF4 pour les variantes 4 bits.

Le pic maximal de mémoire PyTorch allouée
observé pendant les expériences est de 4.49 Go.

Cette mesure ne représente pas nécessairement
l'intégralité de la mémoire GPU consommée.

Les méthodes MLX et bitsandbytes ne sont pas
strictement équivalentes. Les mesures mémoire
et temporelles doivent être comparées avec prudence.

## 9. Protocole expérimental

| Indicateur | Nombre |
|---|---:|
| Modèles | 2 |
| Précisions | 3 |
| Backends | 2 |
| Configurations | 12 |
| Tâches par configuration | 2 |
| Exécutions expérimentales | 24 |
| Images de captioning | 500 |
| Couples de jugement | 200 |
| Légendes générées | 6000 |
| Jugements automatiques | 2400 |
| Jugements automatiques valides | 2396 |
| Annotations humaines | 400 |
| Prédictions automatiques totales | 8400 |

## 10. Résultats du captioning

Les performances sont évaluées à l'aide
des métriques BLEU-4, ROUGE-L et CIDEr,
ainsi que du temps moyen d'inférence
et du pic de mémoire mesuré.

### 10.1 Résultats MLX

| Modèle | Précision | BLEU-4 | ROUGE-L | CIDEr | Temps (s/image) | Mémoire (Go) |
|---|---|---:|---:|---:|---:|---:|
| SmolVLM | fp16 | 0.1661 | 0.4625 | 0.5982 | 0.740 | 2.13 |
| SmolVLM | 8bit | 0.1631 | 0.4595 | 0.5772 | 0.674 | 1.73 |
| SmolVLM | 4bit | 0.1367 | 0.4453 | 0.5010 | 0.776 | 1.52 |
| Qwen2-VL | fp16 | 0.2258 | 0.5131 | 0.6910 | 1.088 | 5.21 |
| Qwen2-VL | 8bit | 0.2233 | 0.5110 | 0.6770 | 0.786 | 3.77 |
| Qwen2-VL | 4bit | 0.2381 | 0.5252 | 0.7907 | 0.592 | 2.99 |

### 10.2 Résultats Hugging Face

| Modèle | Précision | BLEU-4 | ROUGE-L | CIDEr | Temps (s/image) | Mémoire (Go) |
|---|---|---:|---:|---:|---:|---:|
| SmolVLM | fp16 | 0.1687 | 0.4624 | 0.6050 | 1.301 | 1.47 |
| SmolVLM | 8bit | 0.1677 | 0.4633 | 0.6143 | 5.190 | 3.04 |
| SmolVLM | 4bit | 0.1481 | 0.4589 | 0.5409 | 2.699 | 2.86 |
| Qwen2-VL | fp16 | 0.2767 | 0.5488 | 0.8960 | 0.851 | 4.49 |
| Qwen2-VL | 8bit | 0.2776 | 0.5479 | 0.9051 | 3.808 | 2.76 |
| Qwen2-VL | 4bit | 0.3053 | 0.5714 | 1.0138 | 1.263 | 1.92 |

### 10.3 Résultats principaux

Sur le jeu expérimental étudié, Qwen2-VL
en 4 bits obtient le meilleur score CIDEr
sur les deux backends.

Pour Qwen2-VL avec MLX, le passage de la
configuration de référence à 4 bits donne :

- Une réduction du pic mémoire d'environ 42.6 %.
- Une réduction du temps moyen d'environ 45.6 %.
- Une accélération d'environ 1.84 fois.
- Une augmentation observée du CIDEr de 14.4 %.

Sur GPU NVIDIA, Qwen2-VL en 4 bits réduit
la mémoire PyTorch allouée d'environ 57.2 %.

Cependant, sa latence augmente par rapport
à la configuration de référence.

SmolVLM en 4 bits présente une diminution
des métriques de qualité du captioning.

La quantification ne garantit donc pas
systématiquement une amélioration
des performances sur tous les critères.

## 11. Résultats — VLM as a Judge

### 11.1 Discrimination des légendes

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

Qwen2-VL 8 bits avec Hugging Face obtient
le meilleur écart moyen : 2.71 points.

SmolVLM présente une saturation des notes
proches de 5, y compris pour certaines
légendes incorrectes.

### 11.2 Évaluation humaine

Deux évaluateurs ont attribué chacun
200 notes, soit 400 annotations humaines.

| Indicateur | Résultat |
|---|---:|
| Nombre d'évaluateurs | 2 |
| Annotations humaines | 400 |
| Accord exact | 47.5 % |
| Accord à un point près | 98.0 % |
| Spearman inter-évaluateurs | 0.1671 |
| Kappa de Cohen pondéré | 0.1958 |
| Moyenne des légendes de référence | 3.225 |
| Moyenne des légendes désassociées | 3.260 |

### 11.3 Comparaison humain/VLM

| Backend | Modèle | Précision | Spearman |
|---|---|---|---:|
| MLX | SmolVLM | fp16 | -0.0716 |
| MLX | SmolVLM | 8bit | -0.0712 |
| MLX | SmolVLM | 4bit | -0.0146 |
| MLX | Qwen2-VL | fp16 | 0.0357 |
| MLX | Qwen2-VL | 8bit | 0.0127 |
| MLX | Qwen2-VL | 4bit | 0.0283 |
| HF | SmolVLM | fp16 | -0.0864 |
| HF | SmolVLM | 8bit | -0.0381 |
| HF | SmolVLM | 4bit | Indéfinie |
| HF | Qwen2-VL | fp16 | 0.0175 |
| HF | Qwen2-VL | 8bit | 0.0220 |
| HF | Qwen2-VL | 4bit | -0.0032 |

La meilleure corrélation positive observée
est de 0.0357.

Les corrélations sont proches de zéro.
Aucune corrélation calculable n'est
significative au seuil de 5 % selon
les tests exploratoires réalisés.

Pour SmolVLM 4 bits avec Hugging Face,
la corrélation est indéfinie en raison
de scores constants.

Le faible accord entre les évaluateurs
humains limite également la qualité
de la référence utilisée.

Ces résultats montrent que les VLMs
ne peuvent pas être considérés, dans
ce protocole, comme des substituts
fiables au jugement humain.

## 12. Organisation des notebooks

| Notebook | Objectif |
|---|---|
| 01_donnees.ipynb | Préparation, validation et analyse des données |
| 02_baseline.ipynb | Évaluation des configurations de référence |
| 03_modeles_quantifies.ipynb | Comparaison FP16, 8 bits et 4 bits |
| 04_evaluation.ipynb | Métriques, jugement automatique et évaluation humaine |
| 05_demo.ipynb | Validation fonctionnelle de Gradio |
| 06_kaggle_bitsandbytes.ipynb | Expérimentations GPU et comparaison des backends |
| 06_colab_bitsandbytes.ipynb | Notebook original fourni pour Colab |

Les six notebooks expérimentaux ont été exécutés.

Les notebooks locaux complets contiennent
leurs résultats et visualisations.

Pour une publication publique, des versions
sans sorties contenant des images peuvent
être utilisées afin de respecter les droits
de redistribution.

## 13. Installation

### 13.1 Environnement Mac

Depuis la racine du projet :

```bash
bash scripts/setup_mac.sh
source .venv/bin/activate
```

Il est également possible de créer
manuellement un environnement Python :

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Pour reproduire l'environnement local
avec les versions enregistrées :

```bash
python -m pip install -r requirements-lock.txt
```

Le fichier requirements-lock.txt correspond
à l'environnement Mac utilisé dans ce projet.

Il ne doit pas être utilisé directement
comme environnement GPU NVIDIA.

### 13.2 Ouvrir le projet dans VS Code

```bash
open -a "Visual Studio Code" .
```

Sélectionner ensuite l'interpréteur Python
situé dans `.venv`.

### 13.3 Environnement Colab ou Kaggle

Activer un GPU NVIDIA dans le notebook,
puis installer les dépendances GPU :

```bash
python -m pip install -r requirements-colab.txt
```

Utiliser le notebook :

```text
notebooks/06_kaggle_bitsandbytes.ipynb
```

Le notebook Colab original est également
conservé dans le projet.

## 14. Reproduction des expériences

### Étape 1 — Préparation des données

```bash
python -m src.data
```

Cette commande prépare les images et
leurs légendes dans `data/subset/`.

### Étape 2 — Test rapide

```bash
bash scripts/run_quick_test.sh
```

Le test rapide permet de valider
l'environnement avant les expériences complètes.

### Étape 3 — Conversion MLX

```bash
python -m src.convert_mlx
```

### Étape 4 — Expérimentations complètes

```bash
python -m src.run_all
```

Ces commandes sont destinées à reproduire
les expériences. Il n'est pas nécessaire
de les relancer si les résultats sont
déjà disponibles.

### Étape 5 — Évaluation humaine

Pour une nouvelle expérience uniquement :

```bash
python -m src.judge build
```

Cette commande génère les 200 couples
image-légende à évaluer.

Ne pas régénérer le jeu de jugement
d'une expérience déjà annotée sans
sauvegarder les résultats existants.

Lancer l'interface de notation :

```bash
python demo/rate_app.py --name evaluateur1
```

Pour le second évaluateur :

```bash
python demo/rate_app.py --name evaluateur2
```

### Étape 6 — Jugement automatique

```bash
python -m src.run_all --tasks judge
```

### Étape 7 — Évaluation des résultats

```bash
python -m src.evaluate
```

Le script calcule les métriques à partir
des prédictions présentes dans `results/`.

Le notebook 04 permet d'effectuer
l'analyse consolidée des résultats
MLX et GPU ainsi que des annotations humaines.

Dans notre organisation locale, les sauvegardes
des expériences sont conservées séparément :

```text
backups/results_mlx/
backups/results_gpu/
```

Ces sauvegardes restent locales.

## 15. Démonstration interactive

L'application Gradio permet de :

- Charger une image.
- Sélectionner SmolVLM ou Qwen2-VL.
- Sélectionner la précision.
- Générer automatiquement une légende.
- Évaluer la pertinence d'une légende.
- Afficher le temps d'inférence.

### Lancement

```bash
source .venv/bin/activate
python demo/app.py
```

Adresse locale habituelle :

http://127.0.0.1:7860

### Validation

Les six configurations MLX ont été testées.

| Type de test | Nombre |
|---|---:|
| Génération de légendes | 6 |
| Jugement de bonnes légendes | 6 |
| Jugement de mauvaises légendes | 6 |
| Total des tests | 18 |

Les 18 tests ont été exécutés sans erreur technique.

Cela ne signifie pas que toutes les réponses
générées étaient sémantiquement correctes.

Les captures sont conservées localement dans :

```text
demo/screenshots/
```

La vidéo finale est conservée localement dans :

```text
demo/demo_video.mov
```

La vidéo et les captures contenant des images
du dataset ne sont pas destinées à une
redistribution publique sans autorisation.

## 16. Arborescence du projet

```text
vlm-quantization/
|
|-- README.md
|-- .gitignore
|-- requirements.txt
|-- requirements-colab.txt
|-- requirements-lock.txt
|
|-- configs/
|   `-- config.yaml
|
|-- data/
|   |-- FICHE_DONNEES.md
|   `-- subset/
|
|-- notebooks/
|   |-- 01_donnees.ipynb
|   |-- 02_baseline.ipynb
|   |-- 03_modeles_quantifies.ipynb
|   |-- 04_evaluation.ipynb
|   |-- 05_demo.ipynb
|   |-- 06_colab_bitsandbytes.ipynb
|   `-- 06_kaggle_bitsandbytes.ipynb
|
|-- src/
|   |-- __init__.py
|   |-- backends.py
|   |-- caption_folder.py
|   |-- convert_mlx.py
|   |-- data.py
|   |-- evaluate.py
|   |-- judge.py
|   |-- metrics.py
|   |-- run_all.py
|   |-- run_inference.py
|   `-- utils.py
|
|-- scripts/
|   |-- setup_mac.sh
|   `-- run_quick_test.sh
|
|-- models_mlx/
|
|-- results/
|   |-- baseline/
|   |-- quantization/
|   |-- evaluation/
|   `-- demo/
|
|-- demo/
|   |-- app.py
|   |-- rate_app.py
|   |-- screenshots/
|   `-- demo_video.mov
|
|-- docs/
|   |-- FICHE_MODELES.md
|   |-- ETHIQUE.md
|   `-- TACHES.md
|
|-- report/
|   |-- PLAN_RAPPORT.md
|   `-- PLAN_SOUTENANCE.md
|
`-- backups/
```

Cette arborescence représente le projet local complet.

Les environnements virtuels, les poids des modèles,
les images, les archives, les sauvegardes privées
et certains résultats contenant des données protégées
sont exclus de la publication publique.

## 17. Documentation

| Document | Description |
|---|---|
| [Fiche des données](data/FICHE_DONNEES.md) | Dataset, préparation et précautions |
| [Fiche des modèles](docs/FICHE_MODELES.md) | Modèles, quantification et résultats |
| [Réflexion éthique](docs/ETHIQUE.md) | Biais, hallucinations et responsabilité |
| [Répartition des tâches](docs/TACHES.md) | Organisation du groupe |
| [Plan du rapport](report/PLAN_RAPPORT.md) | Structure du rapport scientifique |
| [Plan de soutenance](report/PLAN_SOUTENANCE.md) | Organisation de la présentation orale |

## 18. Correspondance avec le sujet

| Exigence pédagogique | Réalisation | Statut |
|---|---|---|
| Deux petits VLMs | SmolVLM et Qwen2-VL | Terminé |
| Même jeu d'images | 500 images Flickr8k | Terminé |
| Trois précisions | fp16, 8bit, 4bit | Terminé |
| Quantification MLX | Conversion locale | Terminé |
| Quantification bitsandbytes | Colab et Kaggle | Terminé |
| Contrainte mémoire GPU de 12 Go | Pic PyTorch alloué maximal de 4.49 Go ; mémoire GPU totale non mesurée | Mesure partielle |
| Évaluation quantitative | BLEU-4, ROUGE-L, CIDEr | Terminé |
| Évaluation qualitative | Exemples visuels | Terminé |
| Option B | 2400 jugements et 400 annotations humaines | Terminé |
| Corrélation de Spearman | Notebook 04 | Terminé |
| Démonstration interactive | Gradio | Terminé |
| Vidéo courte | demo/demo_video.mov | Terminé |
| Documentation | Fiches et réflexion éthique | Terminé |
| Dépôt GitHub et issues | Publication privée et suivi | Terminé |
| Rapport de 6 à 8 pages | PDF final de 8 pages, conservé localement | Terminé |
| Soutenance de 10 minutes | Présentation orale | Prévue ultérieurement |

## 19. Limites et réflexion éthique

- Risque d'hallucinations visuelles.
- Biais culturels et sociaux.
- Erreurs de reconnaissance des actions.
- Saturation des notes de SmolVLM.
- Faible corrélation entre les humains et les modèles.
- Faible accord inter-évaluateurs.
- Taille limitée du dataset expérimental.
- Différences entre les méthodes de quantification.
- Variabilité des performances selon le matériel.
- Absence de mesure directe de la consommation énergétique.
- Absence de mesure de la mémoire GPU totale.

Les modèles ne doivent pas être utilisés
comme juges autonomes dans des situations
critiques.

La quantification réduit la mémoire dans
plusieurs configurations, mais ses effets
sur la qualité et la vitesse dépendent
du modèle et du backend.

Pour plus de détails :

[Réflexion éthique](docs/ETHIQUE.md)

## 20. Conseils de reproductibilité

- Commencer par un test sur 20 images.
- Fixer la graine aléatoire à 42.
- Conserver les versions des dépendances.
- Ne pas mélanger les résultats MLX et GPU
  sans indiquer le backend.
- Ne pas écraser les prédictions existantes.
- Conserver les annotations humaines originales.
- Ne jamais publier les poids des modèles.
- Respecter les droits associés aux données.
- Sur un Mac avec peu de mémoire, privilégier
  les configurations quantifiées.

## 21. Problèmes fréquents

| Symptôme | Solution |
|---|---|
| Erreur liée à generate() avec MLX | Vérifier la version de mlx-vlm et src/backends.py |
| No module named num2words | Installer num2words dans l'environnement concerné |
| Score automatique NaN | Vérifier le format de la réponse et le prompt |
| Mémoire insuffisante | Utiliser SmolVLM ou une précision plus faible |
| Modèle MLX introuvable | Vérifier models_mlx/ ou effectuer la conversion |
| Gradio inaccessible | Vérifier que le serveur local est lancé |

## 22. Conclusion

Cette étude montre que la quantification
des modèles vision-langage peut constituer
une solution intéressante pour réduire
les ressources nécessaires à l'inférence.

Dans notre protocole, Qwen2-VL 4 bits
présente un compromis particulièrement
intéressant pour le captioning sur Mac.

Qwen2-VL 8 bits avec Hugging Face présente
la meilleure discrimination moyenne entre
les deux catégories de légendes.

Cependant, les faibles corrélations avec
les évaluations humaines montrent que
la qualité du captioning ne garantit pas
la fiabilité d'un VLM comme juge.

La quantification doit donc être évaluée
selon le modèle, le matériel et la tâche,
en tenant compte des limites scientifiques
et éthiques.

## 23. Références

- SmolVLM :
  https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct

- Qwen2-VL :
  https://huggingface.co/Qwen/Qwen2-VL-2B-Instruct

- Flickr8k :
  https://huggingface.co/datasets/jxie/flickr8k

- MLX :
  https://github.com/ml-explore/mlx

- MLX-VLM :
  https://github.com/Blaizzy/mlx-vlm

- Hugging Face Transformers :
  https://huggingface.co/docs/transformers/

- Bitsandbytes :
  https://github.com/bitsandbytes-foundation/bitsandbytes

- Gradio :
  https://www.gradio.app/

---

**Projet académique — EMSI Rabat — 2026/2027**

**El Mouhandiz Fatima Zahra | Yacoubi Rayane | Bahi Chama**



## État final du suivi GitHub

- Dépôt GitHub synchronisé.
- 11 issues restantes, toutes clôturées.
- Aucune issue ouverte.
- Rapport scientifique final de 8 pages réalisé avec Prism/LaTeX.
- Présentation orale prévue ultérieurement, à l'approche de la soutenance.

Le rapport final est conservé localement dans :

`report/Rapport_Final_Projet7_VLM_Quantization.pdf`

Le dépôt est actuellement privé.
La redistribution des photographies et du rapport nécessite
une vérification préalable des droits d'utilisation.

La présentation de soutenance n'est pas incluse dans
le périmètre actuellement finalisé.
