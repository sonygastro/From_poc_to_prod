# StackOverflow Tag Predictor

Suggère les tags d'une question StackOverflow à partir de son titre, et gère le cycle de vie des modèles qui font cette prédiction.

## Modèles

**Type de modèle**:
La famille d'un modèle, définie par son algorithme : `tfidf_logreg` ou `bert`.
_Avoid_: modèle (seul), architecture

**Version de modèle**:
Le résultat immuable d'un entraînement d'un type de modèle : ses poids, son seuil, ses hyperparamètres, ses métriques et l'empreinte des données qui l'ont produit. Chaque entraînement crée une nouvelle version ; aucune n'est modifiée ni écrasée.
_Avoid_: run, checkpoint, artefact, modèle (seul)

**Version de production**:
La version de modèle désignée, pour un type de modèle, comme celle que l'application publique doit servir. Changer de version de production ne crée ni ne modifie aucune version de modèle.
_Avoid_: modèle servi, modèle courant, latest

**Version candidate**:
Une version de modèle qui n'a jamais été version de production. Elle reste traçable, mais seule une promotion la fait servir.
_Avoid_: brouillon, version rejetée

**Promotion**:
Le fait de désigner une version candidate comme nouvelle version de production. Elle n'a lieu que si la candidate bat la version de production actuelle sur le jeu de validation, de façon significative et à empreinte des données identique ; le jeu de test n'intervient jamais dans cette décision.
_Avoid_: déploiement, release, mise à jour du modèle

**Empreinte des données**:
L'identifiant qui permet de savoir si deux versions de modèle ont été entraînées et évaluées exactement sur les mêmes données : mêmes posts bruts et même découpage en entraînement, validation et test.
_Avoid_: hash, version du dataset
