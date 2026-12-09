# Seuls les poids des versions de production sont dans git

Chaque entraînement crée une version de modèle, mais git ne reçoit les poids que des versions qui ont été version de production ; les versions candidates n'y laissent que leurs métadonnées, et leurs poids restent en local. On garde ainsi la traçabilité de tous les entraînements et le retour arrière sur n'importe quelle ancienne version de production, tandis que le repo ne grossit qu'à chaque promotion (14 Mo pour TF-IDF). Le rendu du projet exige en outre que les modèles livrés, avec le nom de l'auteur, soient directement dans le repo.

## Considered Options

- **Tous les poids dans git** : chaque ré-entraînement committé ajoute 14 à 55 Mo à l'historique, pour toujours, y compris pour des versions jamais servies.
- **Git LFS** : le quota gratuit de GitHub (10 Go de stockage, 10 Go de bande passante par mois) est consommé par chaque checkout de la CI et chaque build d'image ; au-delà, le repo ne contient plus que des pointeurs et le rendu devient inutilisable.
- **Releases GitHub** : pas de limite de taille ni de bande passante, mais les poids sortent du repo cloné, ce qui casse la consigne du rendu et ajoute une étape de téléchargement au build et à la CI.
- **MLflow** : un serveur de suivi et un registre de modèles sont plus lourds que nécessaire pour deux types de modèle et un seul auteur.

## Consequences

- Les poids d'une version candidate n'existent que sur la machine qui l'a entraînée : si elle est perdue, la version reste traçable mais doit être ré-entraînée pour être promue.
- Une promotion ajoute les poids à git ; ils n'en sortent plus, même si la version est ensuite remplacée. C'est ce qui rend le retour arrière possible.
