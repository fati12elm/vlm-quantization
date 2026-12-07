# Plan du rapport (6 à 8 pages)

1. **Introduction** (0,5 p) : problème, pourquoi quantifier un VLM, objectifs.
2. **État de l'art court** (0,5 à 1 p) : VLMs, quantification (LLM.int8, NF4, quantification MLX), CIDEr / Spearman.
3. **Données et protocole** (1 p) : Flickr8k, sous-ensemble, prétraitement, option choisie, graine, matériel.
4. **Modèles et méthode** (1 p) : les deux VLMs, les trois précisions, prompts (légende et juge), backends MLX vs bitsandbytes.
5. **Résultats** (2 à 3 p) : tableau qualité / vitesse / mémoire, courbes, exemples visuels (cas où le 4 bits échoue),
   option B : écart bonne/mauvaise légende et corrélation avec les humains.
6. **Discussion** (1 p) : compromis mémoire/qualité, limites (500 images, un seul prompt, différences MLX/bitsandbytes), éthique.
7. **Conclusion** (0,5 p) et **références**.

Annexe : lien du dépôt GitHub, contributions de chaque membre.
