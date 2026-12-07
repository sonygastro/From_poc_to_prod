# StackOverflow Tag Predictor — From POC to Prod

**Auteur :** Franklin Kalfadang · EPF

Suggérer automatiquement les tags d'une question StackOverflow à partir de son **titre**.
Deux modèles sont livrés, entraînés et évalués selon le même protocole :

| Livrable | Type | Fichier(s) |
|---|---|---|
| Machine learning | TF-IDF (mots + caractères) + régression logistique One-vs-Rest | [`models/franklin_kalfadang_tfidf_logreg/`](models/franklin_kalfadang_tfidf_logreg/) |
| Deep learning | BERT-small fine-tuné, tête multi-label | [`models/franklin_kalfadang_bert/`](models/franklin_kalfadang_bert/) |

---

## 1. Le problème

**Valeur métier :** proposer des tags pertinents au moment où l'utilisateur rédige sa question → meilleur
référencement, moins de modération manuelle, questions plus vite routées vers les bons experts.

**Données :** 9 999 lignes au format *long* (une ligne par couple post × tag) → **4 609 posts**, 681 tags.
Seule information exploitable : le titre (~8 mots en médiane). Détails dans le
[notebook d'exploration](notebooks/01_exploration.ipynb).

**Cadrage : classification multi-label.** Un post a 1 à 5 tags (2 en moyenne), on les prédit tous :

```
entrée  : "return all results from a mysql row seperated by commas matching a value"
sortie  : {php, mysql}
          → vecteur binaire sur les 50 tags :   php=1  mysql=1  java=0  c#=0 ...
modèle  : une probabilité indépendante par tag (sigmoïde) → tags au-dessus d'un seuil
```

**Choix structurants**

- **Top-50 tags**, calculés **sur le train uniquement** (pas de fuite). 84 % des posts sont couverts ;
  le tag le plus rare garde ~33 exemples. Les posts sans aucun de ces tags sont exclus (limite documentée).
- `tag_id` et `tag_position` **ne sont pas des features** : ils décrivent la cible.
- Split **70 / 15 / 15** stratifié sur le tag principal. La validation sert à choisir les hyperparamètres
  et le **seuil de décision** ; le test n'est utilisé qu'une fois, pour le score final.
- Règle de décision commune : tags dont la probabilité ≥ seuil, et au moins un tag par post.

## 2. Critères de succès

| # | Critère | Pourquoi |
|---|---|---|
| C1 | F1-micro ≥ **3×** celui d'une baseline naïve (prédire les fréquences des tags) | Prouver que le modèle apprend réellement du texte |
| C2 | Precision@1 ≥ **0.60** et Recall@3 ≥ **0.65** | Usage réel : on suggère ~3 tags, le premier doit être juste la plupart du temps |
| C3 | Le modèle DL n'est retenu pour la prod que s'il bat le ML **de façon significative** | Un modèle plus lourd doit justifier son coût |

## 3. Résultats (jeu de test, 572 posts)

| Modèle | F1-micro | F1-macro | Precision@1 | Recall@3 | Seuil | Entraînement | Latence (1 titre, CPU/MPS) | Taille |
|---|---|---|---|---|---|---|---|---|
| Baseline naïve (fréquences) | 0.149 | 0.009 | 0.133 | 0.272 | 0.10 | — | — | — |
| **TF-IDF + LogReg** | **0.568** | **0.528** | **0.643** | **0.707** | 0.20 | 3 s | ~2 ms | 14 Mo |
| BERT-small fine-tuné | 0.557 | 0.493 | 0.640 | 0.677 | 0.55 | 2 min (Apple MPS) | ~3 ms | 56 Mo |

- **C1 ✅** les deux modèles font ~3.8× la baseline.
- **C2 ✅** les deux modèles atteignent les seuils.
- **C3 ❌ pour BERT** : il fait jeu égal avec le TF-IDF (écart de 1 point, dans le bruit pour 572 posts).
  Un DistilBERT 2× plus gros testé en validation plafonne aussi à ~0.57 → la limite vient de
  l'information disponible (titres très courts, 2 700 exemples d'entraînement), pas de la taille du modèle.

**Recommandation : mettre en production le modèle TF-IDF + LogReg** — même qualité, 4× plus léger,
pas de GPU ni de torch, ré-entraînable en quelques secondes.

Métriques complètes et historique d'entraînement : [`reports/`](reports/).

### Ce qu'on a appris en route

- **BERT s'effondrait sur la baseline** au premier essai : avec ~2 tags positifs sur 50, la tête de
  classification apprend d'abord à « tout prédire bas » et reste bloquée sur ce plateau.
  Corrigé par deux pratiques standard : biais de la tête initialisé au log-odds des fréquences des tags,
  et learning rate plus élevé pour la tête (3e-3) que pour l'encodeur pré-entraîné (1e-4).
- Le **tokenizer par défaut de scikit-learn supprime `#` et `+`** : `c#`, `c++` et `.net` devenaient
  `c` et `net`. Un motif de tokenisation dédié les conserve (testé dans `tests/test_models.py`).
- Le lien avec le **target encoding** : la régression logistique apprend un poids par couple (mot, tag),
  un équivalent « appris » d'un encodage du mot par la cible. Même règle que pour le target encoding :
  toute statistique liée à la cible (ici le choix du top-K) se calcule sur le train uniquement.

## 4. Structure du projet

```
├── data/raw/stackoverflow_posts.csv     dataset fourni
├── notebooks/01_exploration.ipynb       exploration (phase POC uniquement)
├── src/so_tagger/                       code de production (package Python)
│   ├── config.py                        chemins et paramètres par défaut
│   ├── data.py                          chargement, nettoyage, regroupement par post, split
│   ├── labels.py                        espace des tags (top-K) et encodage binaire
│   ├── metrics.py                       métriques, règle de décision, réglage du seuil
│   ├── models/
│   │   ├── base.py                      interface commune TagModel + sauvegarde / chargement
│   │   ├── ml.py                        TF-IDF + régression logistique
│   │   └── bert.py                      BERT fine-tuné (torch / transformers)
│   ├── train.py                         CLI : entraîner, évaluer, sauvegarder
│   ├── evaluate.py                      CLI : ré-évaluer un modèle sauvegardé depuis le disque
│   ├── predict.py                       CLI : prédire des tags
│   └── api.py                           micro-service FastAPI
├── models/franklin_kalfadang_*/         modèles entraînés + metadata.json (classes, seuil, scores)
├── reports/                             métriques de chaque entraînement (JSON)
├── tests/                               tests unitaires et d'API (pytest)
├── Dockerfile · Makefile · .github/workflows/ci.yml
└── pyproject.toml · uv.lock             dépendances figées → environnement reproductible
```

Chaque modèle implémente la même interface (`predict_proba`, `predict`, `save`, `load_model`) :
l'entraînement, l'évaluation et l'API ne savent pas quel modèle ils manipulent.

## 5. Utilisation

Prérequis : [uv](https://docs.astral.sh/uv/) (gère Python 3.12 et les dépendances).

```bash
make install        # uv sync --extra dl
make test           # 21 tests rapides (pytest -m slow pour le test BERT)

make train-ml       # python -m so_tagger.train ml
make train-bert     # python -m so_tagger.train bert   (GPU / Apple MPS si disponible)
make evaluate       # recharge les modèles depuis le disque et recalcule les scores de test

uv run python -m so_tagger.predict "How to use LINQ group by in C#"
#   -> c# (1.00), linq (0.89)
uv run python -m so_tagger.predict --model models/franklin_kalfadang_bert "Center a div with CSS"
```

**API**

```bash
make serve          # http://localhost:8000/docs
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"titles": ["How to use LINQ group by in C#"]}'
# {"model":"tfidf_logreg","predictions":[[{"tag":"c#","score":0.9981},{"tag":"linq","score":0.8942}]]}
```

Le modèle servi se choisit avec `SO_TAGGER_MODEL_DIR` (TF-IDF par défaut).

**Docker** (image légère, modèle TF-IDF, sans torch) : `make docker`.

## 6. Du POC à la production

Ce qui est **déjà en place** dans ce repo :

| Recommandation du cours | Mise en œuvre |
|---|---|
| Code organisé | package `src/so_tagger`, une responsabilité par module |
| Gestion de versions | git + GitHub |
| Bonnes pratiques | interface commune aux modèles, config centralisée, pas de fuite de données |
| Portable et reproductible | `uv.lock`, seeds fixés, `evaluate` reproduit les scores depuis le disque |
| Notebooks limités à l'exploration | un seul notebook, toute la logique est dans le package |
| Tests | données, métriques, tokenisation, sauvegarde/chargement, API |
| Automatisation | Makefile + CI GitHub Actions (lint, tests, vérification du modèle) |
| Micro-service | API FastAPI validée par Pydantic + Dockerfile |

**Étapes suivantes proposées** pour une vraie mise en production :

1. **Déploiement** : image Docker sur un service managé (Cloud Run, ECS, Azure Container Apps)
   avec auto-scaling ; le TF-IDF tient sur un petit CPU.
2. **Registre de modèles** (MLflow) : versionner chaque modèle avec ses données, hyperparamètres et
   métriques, plutôt que dans git. Indispensable dès que les modèles grossissent.
3. **Monitoring** : latence et erreurs de l'API ; dérive des données (vocabulaire nouveau, nouveaux tags) ;
   qualité en ligne en comparant les tags suggérés aux tags finalement choisis par l'utilisateur.
4. **Ré-entraînement planifié** sur les nouvelles questions, avec une porte de qualité : le nouveau modèle
   n'est promu que s'il bat le modèle en production sur un jeu de test commun.
5. **Améliorations du modèle** : utiliser le corps de la question (le titre seul plafonne à ~0.57 de F1),
   seuils par tag au lieu d'un seuil global, couvrir plus de tags quand les données le permettent.

## 7. Limites

- 16 % des posts n'ont aucun tag du top-50 et sont exclus : le modèle ne suggère que ces 50 tags.
- Jeu de test de 572 posts : un écart de ±1–2 points entre modèles n'est pas significatif.
- Le split est stratifié sur le tag principal, pas sur l'ensemble des tags.
- Le modèle scikit-learn est sérialisé avec joblib : il doit être rechargé avec la même version de
  scikit-learn (garantie par `uv.lock` et le Dockerfile).
