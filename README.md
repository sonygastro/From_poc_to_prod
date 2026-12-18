# StackOverflow Tag Predictor — From POC to Prod

**Auteur :** Franklin Kalfadang · EPF

Suggérer automatiquement les tags d'une question StackOverflow à partir de son **titre**.
Deux modèles sont livrés, entraînés et évalués selon le même protocole :

| Livrable | Type | Fichier(s) |
|---|---|---|
| Machine learning | TF-IDF (mots + caractères) + régression logistique One-vs-Rest | [`models/franklin_kalfadang_tfidf_logreg/`](models/franklin_kalfadang_tfidf_logreg/) |
| Deep learning | BERT-small fine-tuné, tête multi-label | [`models/franklin_kalfadang_bert/`](models/franklin_kalfadang_bert/) |

### Application en ligne

**URL publique : <https://from-poc-to-prod.onrender.com>**
— page de test à la racine, documentation de l'API sur `/docs`, sans compte ni installation.

> ⏳ Le service gratuit se met en veille après 15 minutes sans visite : **le premier chargement peut
> prendre environ une minute**. Ensuite, les réponses sont immédiates.

L'application sert la version de production du modèle TF-IDF, indiquée sur la page et sur `/health`.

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
│   ├── registry.py                      versions de modèle : création, promotion, empreinte des données
│   ├── promote.py                       CLI : promouvoir une version candidate
│   ├── predict.py                       CLI : prédire des tags
│   ├── api.py                           micro-service FastAPI
│   └── static/index.html                page de test (tags, bascule de modèle, explication des tags)
├── models/franklin_kalfadang_<type>/    un dossier par type de modèle (voir GLOSSARY.md)
│   ├── PRODUCTION                       pointeur : identifiant de la version de production
│   └── <AAAAMMJJ-HHMMSS>/               une version : poids + metadata.json (classes, seuil, scores,
│                                        empreinte des données, commit)
├── reports/                             métriques de chaque version de modèle (JSON)
├── tests/                               tests unitaires et d'API (pytest)
├── scripts/wait_for_version.py          CI : attendre que l'URL publique serve la version de production
├── scripts/train_candidate.sh          entraîner une candidate TF-IDF, tenter sa promotion, committer
├── docs/                                ADR et mise en place du déploiement
├── Dockerfile · Makefile · .github/workflows/ci.yml · .github/workflows/train.yml
├── pyproject.toml · uv.lock             dépendances (source de vérité) et versions figées
└── requirements*.txt                    les mêmes versions, pour pip (générés depuis uv.lock)
```

Chaque modèle implémente la même interface (`predict_proba`, `predict`, `save`, `load_model`) :
l'entraînement, l'évaluation et l'API ne savent pas quel modèle ils manipulent.

## 5. Démarrage rapide

Prérequis : **git** et **Python ≥ 3.11** (3.12 recommandé).

```bash
git clone https://github.com/sonygastro/From_poc_to_prod.git
cd From_poc_to_prod
```

### Option A — avec pip (aucun outil à installer)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt    # choisir le fichier selon le besoin, voir ci-dessous
```

| Fichier | Contenu | Pour |
|---|---|---|
| `requirements.txt` | modèle TF-IDF, prédiction, API (léger, sans torch) | utiliser le modèle recommandé |
| `requirements-dl.txt` | + torch et transformers (~1 Go) | utiliser ou ré-entraîner BERT |
| `requirements-dev.txt` | + pytest, ruff, Jupyter | lancer les tests et le notebook |

Ces fichiers sont générés depuis `uv.lock` : mêmes versions exactes, quel que soit l'outil.

### Option B — avec uv (recommandé, plus rapide)

[uv](https://docs.astral.sh/uv/) installe lui-même la bonne version de Python et les dépendances figées :

```bash
uv sync                 # socle + outils de dev
uv sync --extra dl      # + torch / transformers pour BERT
```

Préfixer ensuite les commandes par `uv run` (ex. `uv run python -m so_tagger.predict "..."`).

### Commandes

```bash
# Prédire des tags
python -m so_tagger.predict "How to use LINQ group by in C#"
#   -> c# (1.00), linq (0.89)
python -m so_tagger.predict --model models/franklin_kalfadang_bert "Center a div with CSS"

# Vérifier que les modèles livrés reproduisent les scores du README
python -m so_tagger.evaluate models/franklin_kalfadang_tfidf_logreg models/franklin_kalfadang_bert

# Ré-entraîner : crée une nouvelle version candidate (models/<type>/<AAAAMMJJ-HHMMSS>/ et son
# rapport dans reports/) et affiche ses métriques de validation à côté de celles de la version
# de production. La version de production ne change pas.
python -m so_tagger.train ml
python -m so_tagger.train bert     # GPU NVIDIA ou Apple MPS utilisé si disponible

# Promouvoir une version candidate en version de production (voir ci-dessous)
python -m so_tagger.promote tfidf_logreg 20261209-121940

# Tests
pytest                             # 86 tests rapides
pytest -m slow                     # + test BERT (télécharge un mini-modèle)
```

Avec uv, les mêmes commandes existent en raccourcis dans le `Makefile` :
`make install`, `make test`, `make train-ml`, `make train-bert`, `make evaluate`, `make serve`,
`make promote TYPE=tfidf_logreg VERSION=<identifiant>`.

### Versions de modèle, promotion et retour arrière

Vocabulaire : [`GLOSSARY.md`](GLOSSARY.md). Pour chaque type de modèle, le fichier
`models/franklin_kalfadang_<type>/PRODUCTION` désigne la version de production, celle que l'API sert par défaut (une autre version peut être choisie, voir [API](#api)).

1. **Entraîner** : `python -m so_tagger.train ml` crée une version candidate et affiche ses métriques
   de validation à côté de celles de la version de production.
2. **Promouvoir** : `python -m so_tagger.promote tfidf_logreg <identifiant>`. La promotion est acceptée
   seulement si la candidate bat la version de production **sur le jeu de validation**, de façon
   significative (bootstrap apparié : borne basse de l'intervalle à 90 % de l'écart de F1-micro
   au-dessus de 0) et avec la même empreinte des données. Les métriques de test sont affichées pour
   information et ne décident jamais. Une promotion refusée donne sa raison et ne modifie rien.
3. **Ouvrir une PR** avec le pointeur modifié et les poids de la nouvelle version, que la promotion a
   ajoutés à git (`git add --force`). Les métadonnées des versions candidates peuvent aussi être committées.
4. **Merger** : la CI vérifie que la nouvelle version de production reproduit ses métriques, construit
   et teste l'image Docker, puis la **met en ligne automatiquement** : le job `deploy` déclenche Render et
   attend que l'URL publique annonce la nouvelle version sur `/health` (5 minutes au plus).

**Retour arrière** : annuler le commit de promotion (`git revert <commit>`) et merger ce revert sur `main`.
Le pointeur revient sur l'ancienne version, dont les poids sont toujours dans le repo
([ADR-0001](docs/adr/0001-poids-des-versions-de-production-dans-git.md)), et la CI remet cette ancienne
version en ligne de la même façon. Aucune action n'est nécessaire sur Render.

Mise en place du déploiement (une seule fois) : [`docs/deploiement-render.md`](docs/deploiement-render.md).

### Entraîner depuis GitHub

Les étapes 1 à 3 se font aussi sans machine locale, pour le modèle TF-IDF. Le workflow **Entraîner une
version candidate** (onglet *Actions* de GitHub, ou lien **Lancer un entraînement** de l'onglet Modèles
de la page) prend en entrée `C` et `seed`, puis lance [`scripts/train_candidate.sh`](scripts/train_candidate.sh) :

1. il entraîne une version candidate à partir de `main`, donc avec un commit exact et sans modification
   non committée ;
2. il tente sa promotion, avec la règle ci-dessus ;
3. il ouvre une PR qui contient toujours les métadonnées et le rapport de la version, plus ses poids et
   le pointeur `PRODUCTION` si la promotion l'a acceptée.

La description de la PR donne les paramètres, la décision et sa raison, l'écart de F1-micro sur la
validation avec son intervalle à 90 %, et les métriques de test pour mémoire. La CI tourne sur la branche
de la PR. **Merger reste le contrôle humain** ; ensuite la CI met en ligne comme d'habitude, et la version
apparaît dans l'onglet Modèles, grisée si elle reste candidate. Une `seed` autre que 42 change le découpage,
donc l'empreinte des données : la promotion est alors toujours refusée. Le même script marche en local
depuis un checkout propre (`scripts/train_candidate.sh 30 42`) ; il ne pousse rien.

Réglage à faire une seule fois : *Settings → Actions → General → Workflow permissions*, cocher **Allow
GitHub Actions to create and approve pull requests**. Sans ce réglage, le workflow pousse quand même la
branche et lance la CI dessus, puis donne dans son résumé le lien pour ouvrir la PR à la main.

### API

```bash
uvicorn so_tagger.api:app --port 8000     # page de test : http://localhost:8000/  ·  doc : /docs
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"titles": ["How to use LINQ group by in C#"]}'
# {"model":"tfidf_logreg","predictions":[[{"tag":"c#","score":0.9981},{"tag":"linq","score":0.8942}]]}
```

**Page de test** (`http://localhost:8000/`) : on tape un titre, on voit les tags suggérés et leurs scores,
on bascule d'un modèle à l'autre, et le panneau **« Pourquoi ces tags ? »** surligne, pour le tag choisi, les mots
du titre qui font monter ou baisser son score.

**Explication des tags** (`POST /explain`, modèle TF-IDF seulement) : le modèle est linéaire, donc le log-odds
d'un tag vaut exactement son intercept plus, pour chaque n-gramme du titre, poids × valeur TF-IDF. Chaque
n-gramme est rattaché aux mots dont il vient (un bigramme est partagé entre ses deux mots, un n-gramme de
caractères revient à son mot), et la somme des contributions des mots plus l'intercept redonne le log-odds, sans
approximation. `curl -X POST localhost:8000/explain -H 'Content-Type: application/json' -d '{"title": "How to
merge two dictionaries in Python"}'` : `Python` +6,8 et `dictionaries` +1,1 pour `python`. BERT ne s'explique
pas ainsi (erreur 422).

L'API charge les deux modèles s'ils sont disponibles ; le premier (TF-IDF) est celui par défaut.
`/predict` accepte un champ `"model"` (`"tfidf_logreg"` ou `"bert"`), `/models` liste les modèles chargés
avec leur version et leurs scores de test, `/scores` renvoie le score de chaque tag pour chaque modèle.
`/health` indique la version servie par défaut et son empreinte des données, que la page de test affiche aussi.

**Choisir une version de modèle.** Par défaut, chaque modèle répond avec sa version de production, mais
toute version dont les poids sont présents peut être choisie : une ancienne version de production (ses
poids sont dans git), ou en local une version candidate qu'on vient d'entraîner. `/models` liste ces
versions pour chaque modèle (la plus récente d'abord, avec ses hyperparamètres, ses scores de validation
et de test, et laquelle est en production), ainsi que les versions candidates dont seules les métadonnées
sont là (`"has_weights": false`) : elles sont listées pour suivre les entraînements, mais pas choisissables. `/predict` accepte un champ `"version"`, `/scores` un champ
`"versions": {"tfidf_logreg": "<identifiant>"}`, `/predict-file` un paramètre répétable
`version=tfidf_logreg:<identifiant>` ; chaque réponse indique la version qui a répondu. Une version
absente donne une erreur 404 qui liste les versions disponibles. Sur la page de test, la liste déroulante
**Version** s'applique au modèle affiché, pour un titre comme pour un fichier, et le tableau **Versions du
modèle** de l'onglet Modèles montre toutes les versions connues, les versions candidates sans poids grisées :
date d'entraînement, hyperparamètres, F1 de validation (celle qui décide d'une promotion) et de test (pour
mémoire), commit du code (lien
vers GitHub, signalé s'il y avait des modifications non committées) et empreinte des données (signalée si elle
diffère de celle de la version de production). Un clic sur une ligne choisit cette version. Choisir une version ne change
pas la version de production : seule une promotion le fait.

**Régler le seuil et le nombre de tags.** Chaque prédiction accepte un seuil de décision (par défaut
celui de la version, calé sur la validation) et un nombre maximum de tags par titre (par défaut sans
limite) : champs `"threshold"` et `"max_tags"` de `/predict` et `/explain`, `"thresholds":
{"tfidf_logreg": 0.3}` et `"max_tags"` de `/scores`, paramètres `threshold=tfidf_logreg:0.3`
(répétable) et `max_tags=3` de `/predict-file`. Ils ne changent que les tags suggérés : ni la version, ni
ses scores, qui restent ceux de son propre seuil. Sur la page de test, le panneau **Réglages** de l'onglet
Prédire s'applique au modèle affiché, pour un titre comme pour un fichier.
`/predict-file` prédit tout un fichier envoyé (CSV avec une colonne `title`, ou TXT avec un titre par
ligne ; 5 000 titres au maximum) : `curl -F file=@questions.csv localhost:8000/predict-file`.
La page de test propose le même envoi de fichier, avec un tableau filtrable et un export CSV des résultats.
Les modèles servis se choisissent avec `SO_TAGGER_MODEL_DIRS` (dossiers séparés par des virgules) :
un dossier de type de modèle sert sa version de production, un dossier de version sert cette version
(pour essayer une candidate : `SO_TAGGER_MODEL_DIRS=models/franklin_kalfadang_tfidf_logreg/<identifiant>`).
Un modèle qui ne peut pas être chargé (BERT sans torch) est ignoré.

**Docker** (image légère, sans torch) : l'image contient les versions du modèle TF-IDF dont les poids
sont présents, soit, depuis un clone git, toutes les versions qui ont été en production (environ 14 Mo
chacune). Elle sert par défaut la version de production lue dans le pointeur ; le build échoue si le
pointeur désigne une version sans poids. Le conteneur écoute sur `$PORT` s'il est défini, sinon sur 8000.
`docker build -t so-tagger . && docker run -p 8000:8000 so-tagger`

### Mettre à jour les dépendances

`pyproject.toml` est la source de vérité. Après un changement de dépendance :
`uv lock && make requirements` (régénère les trois fichiers ; la CI vérifie qu'ils sont à jour).

## 6. Du POC à la production

Ce qui est **déjà en place** dans ce repo :

| Recommandation du cours | Mise en œuvre |
|---|---|
| Code organisé | package `src/so_tagger`, une responsabilité par module |
| Gestion de versions | git + GitHub |
| Bonnes pratiques | interface commune aux modèles, config centralisée, pas de fuite de données |
| Portable et reproductible | `uv.lock` + `requirements*.txt`, seeds fixés, `evaluate` reproduit les scores depuis le disque |
| Notebooks limités à l'exploration | un seul notebook, toute la logique est dans le package |
| Tests | données, métriques, tokenisation, sauvegarde/chargement, API |
| Automatisation | Makefile + CI GitHub Actions (lint, tests, vérification du modèle) |
| Gestion des modèles | versions traçables (données, code, librairies), promotion sur la validation, retour arrière par revert |
| Micro-service | API FastAPI validée par Pydantic + Dockerfile |
| Déploiement continu | chaque push sur `main` testé met la version de production en ligne sur Render, vérifiée par la CI |

**Étapes suivantes proposées** pour une vraie mise en production :

1. **Hébergement de production** : l'offre gratuite de Render (512 Mo, mise en veille) suffit pour une
   démonstration ; un vrai service demanderait une instance toujours active avec auto-scaling.
2. **Registre de modèles externe** (MLflow) : les versions de modèle vivent aujourd'hui dans git
   (ADR-0001) ; un registre externe devient nécessaire dès que les modèles grossissent.
3. **Monitoring** : latence et erreurs de l'API ; dérive des données (vocabulaire nouveau, nouveaux tags) ;
   qualité en ligne en comparant les tags suggérés aux tags finalement choisis par l'utilisateur.
4. **Ré-entraînement planifié** sur les nouvelles questions, passant par la même règle de promotion.
5. **Améliorations du modèle** : utiliser le corps de la question (le titre seul plafonne à ~0.57 de F1),
   seuils par tag au lieu d'un seuil global, couvrir plus de tags quand les données le permettent.

## 7. Limites

- 16 % des posts n'ont aucun tag du top-50 et sont exclus : le modèle ne suggère que ces 50 tags.
- Jeu de test de 572 posts : un écart de ±1–2 points entre modèles n'est pas significatif.
- Le split est stratifié sur le tag principal, pas sur l'ensemble des tags.
- Le modèle scikit-learn est sérialisé avec joblib : il doit être rechargé avec la même version de
  scikit-learn (garantie par `uv.lock` et le Dockerfile).
