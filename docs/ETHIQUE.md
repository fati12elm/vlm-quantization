# Réflexion éthique

## Biais des modèles

Les images et les légendes de Flickr8k peuvent présenter des biais culturels et sociaux, notamment dans la représentation des personnes et de leurs activités.
Les modèles peuvent reproduire ces biais : dans notre démonstration, SmolVLM interprète le mouvement d'une personne comme une danse, tandis que Qwen2-VL le décrit comme une course, sans que l'action réelle soit certaine.

## Hallucinations

Les modèles vision-langage peuvent générer des descriptions contenant des informations incorrectes ou des éléments absents de l'image.
Nos résultats montrent une baisse des métriques de SmolVLM en 4 bits, mais une amélioration de celles de Qwen2-VL en 4 bits.
Nous ne pouvons donc pas conclure que la quantification augmente systématiquement les hallucinations, leur fréquence n'ayant pas été mesurée directement.

## Fiabilité du VLM comme juge

Nos expériences montrent que SmolVLM attribue parfois une note de 5/5 à des légendes incorrectes, ce qui révèle un biais de complaisance.
La meilleure corrélation de Spearman entre les modèles et les humains n'est que de 0.0357.
Le faible accord entre les deux évaluateurs humains limite également la fiabilité de notre référence.
La sensibilité des modèles à la formulation des instructions reste une piste à approfondir.
Un VLM ne doit donc pas remplacer systématiquement le jugement humain.

## Données personnelles et droits d'utilisation

Les images de Flickr8k représentent parfois des personnes identifiables, ce qui nécessite de respecter leur vie privée et les droits associés aux photographies.
Les images originales, les captures et les vidéos contenant ces images doivent rester locales tant que leurs droits de redistribution ne sont pas confirmés.

## Impact environnemental

La quantification permet de réduire les besoins en mémoire : sur MLX, Qwen2-VL passe de 5.21 Go en configuration de référence à 2.99 Go en 4 bits.
Cette optimisation peut favoriser une utilisation plus responsable des ressources informatiques, mais la consommation énergétique n'a pas été mesurée directement dans notre projet.

