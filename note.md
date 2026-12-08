# Notes de projet — From POC to Prod (StackOverflow tag prediction)

Journal de bord : contexte, constats, décisions prises et questions ouvertes.
Mis à jour au fil de nos échanges (méthode « une question à la fois »).

---

## 1. Consignes du prof

**Livrable :**
- Les modèles **avec ton nom dans le nom de fichier**
- Au minimum :
  - 1 modèle de **machine learning**
  - 1 modèle de **deep learning** (potentiellement BERT fine-tuné)
- Rendu : zip de tous les fichiers **ou** lien vers un repo git public
  → repo : https://github.com/sonygastro/From_poc_to_prod

**Ce que la présentation « Introduction POC à Prod » attend (grille implicite) :**

Un bon POC doit contenir :
- [ ] Un critère de succès clairement défini
- [ ] Une documentation sur la façon dont le projet est mené
- [ ] Une composante d'évaluation
- [ ] Une proposition pour passer du POC à la production

Étapes d'un POC ML : évaluer la valeur business, définir/capturer les données,
évaluer la faisabilité, time-boxer les étapes, réunir la bonne équipe.

Recommandations pour un projet ML « production-ready » :
1. [ ] Organiser le code de manière cohérente
2. [ ] Utiliser un gestionnaire de versions (git)
3. [ ] Appliquer les bons patterns / bonnes pratiques de génie logiciel
4. [ ] Rendre le code portable et reproductible
5. [ ] Limiter les notebooks à l'exploration / phase POC
6. [ ] Écrire des tests
7. [ ] Automatiser ce qui peut l'être
8. [ ] Utiliser le cloud si/quand nécessaire
9. [ ] Déployer les modèles en micro-services

---

## 2. Le dataset

Fichier : `data/raw/stackoverflow_posts.csv` (copie de « MMMDE5IN12 StackOverflow Posts.csv »)

| Constat | Valeur |
|---|---|
| Lignes | 9 999 (format **long** : 1 ligne = 1 couple post × tag) |
| Posts uniques | **4 609** |
| Colonnes | `post_id`, `tag_name`, `tag_id`, `tag_position`, `title` |
| Texte disponible | **titre uniquement** (~8 mots en médiane, 1 à 28) |
| Tags distincts | **681**, longue traîne |
| Tags par post | 1 : 1323 · 2 : 1727 · 3 : 1104 · 4 : 365 · 5 : 90 |
| Valeurs manquantes | 4 `tag_name` vides → à supprimer |
| Doublons | aucun |

Top tags : c# (505), php (469), java (361), javascript (268), iphone (248),
python (233), .net (232), asp.net (229), jquery (221), c++ (190)…

`tag_position = 0` = tag principal du post.

**Couverture selon le nombre de tags gardés (top-K) :**

| K | Min. posts/tag | % posts avec ≥1 tag couvert | % couples (post, tag) gardés |
|---|---|---|---|
| 10 | 190 | 56 % | 30 % |
| 20 | 90 | 71 % | 41 % |
| 30 | 55 | 78 % | 48 % |
| 50 | 33 | 84 % | 56 % |
| 100 | 17 | 90 % | 67 % |

**Environnement :** Mac M4 Pro, Python 3.14, torch pas encore installé
(fine-tuning d'un petit BERT faisable en local via MPS).

---

## 3. Cadrage du problème

**Tâche :** prédire les tags d'une question StackOverflow à partir de son titre.

### Entrée / sortie (exemple concret, post 1987552)

Dans le CSV (2 lignes) :

| post_id | tag_name | tag_position | title |
|---|---|---|---|
| 1987552 | php | 0 | return all results from a mysql row seperated by commas matching a value |
| 1987552 | mysql | 1 | return all results from a mysql row seperated by commas matching a value |

Après regroupement par post :
```
title = "return all results from a mysql row seperated by commas matching a value"
tags  = {php, mysql}
```

- **Entrée X** = le titre (texte brut), seule info connue au moment de poser la question
- **Sortie y (multi-label)** = vecteur binaire de taille K, une case par tag
  ```
              c#  php  java  javascript  python  mysql
  y_true  =  [ 0,   1,    0,          0,      0,     1 ]
  y_proba =  [0.02, 0.81, 0.04,      0.10,   0.01,  0.93]  → seuil 0.5 → {php, mysql}
  ```
  Probabilités **indépendantes** par tag (sigmoïde), ne somment pas à 1.
- En multi-classe (alternative), la sortie serait un seul label (`php`, softmax).

⚠️ `tag_id` et `tag_position` **ne sont pas des features** : ce sont des infos sur
la cible → les utiliser en entrée = **data leakage**.

### Options de cadrage discutées

- **A. Multi-classe** : prédire uniquement le tag principal parmi le top-N
- **B. Multi-label** : prédire l'ensemble des tags parmi le top-N ← recommandé
- **C. Les deux** : A en baseline, B en cible

---

## 4. Pistes de modèles

**Machine learning**
- TF-IDF + régression logistique One-vs-Rest (baseline solide)
- **NB-SVM** (Wang & Manning, 2012) : bon candidat pour un 2ᵉ modèle ML

**Deep learning**
- BERT (ou variante légère type DistilBERT) fine-tuné, tête multi-label (sigmoïde + BCE)

### Lien avec le target encoding

Rappel : le target encoding remplace une catégorie par une statistique de la cible
calculée sur cette catégorie.

- **TF-IDF + LogReg** : pas directement. TF-IDF est non supervisé ; la LogReg apprend
  un poids (mot, tag) par optimisation régularisée, pas par moyenne calculée.
- **Naive Bayes / NB-SVM** : **oui, c'est du target encoding sur les mots.**
  NB calcule P(mot | tag) par comptage. NB-SVM pondère les features par le
  *log-count ratio* `r = log(fréq. du mot dans le tag / fréq. hors tag)` puis
  entraîne un modèle linéaire dessus.
- **BERT** : non. Embeddings issus du pré-entraînement, ajustés par gradient.

**Même piège qu'en target encoding : la fuite.** Toute statistique dépendant de la
cible se calcule **sur le train uniquement** : ratios NB, mais aussi **choix des
top-K tags**. Principe d'architecture : tout dans un `Pipeline` fitté sur le train.

---

## 5. Décisions

| # | Sujet | Décision | Statut |
|---|---|---|---|
| 1 | Cadrage | Multi-label | ✅ |
| 1b | Nombre de tags K | 50, calculé sur le train uniquement (paramètre `--top-k`) | ✅ |
| 1c | Posts sans tag du top-K (~16 %) | Exclus du train/test, documenté comme limite | ✅ |
| 2 | Critères de succès | C1 : F1-micro ≥ 3× baseline · C2 : P@1 ≥ 0.60 et R@3 ≥ 0.65 · C3 : le DL ne va en prod que s'il bat le ML nettement | ✅ |
| 3 | Split | 70/15/15 stratifié sur le tag principal ; val = hyperparamètres + seuil ; test utilisé une seule fois | ✅ |
| 4 | Structure | Package `src/so_tagger`, interface commune `TagModel`, uv + lockfile, pytest, ruff, CI, Makefile | ✅ |
| 5 | Modèle ML | TF-IDF mots (1-2) + caractères (2-5) + LogReg One-vs-Rest, C=10 (plateau entre 3 et 30 en val) | ✅ |
| 6 | Modèle DL | BERT-small (`google/bert_uncased_L-4_H-512_A-8`), sauvegardé en fp16 (56 Mo < limite GitHub 100 Mo), entraîné en local sur MPS | ✅ |
| 7 | Prod | API FastAPI + Docker (modèle TF-IDF), CI GitHub Actions | ✅ |
| 8 | Nom dans les fichiers | `franklin_kalfadang` | ✅ |

## 6. Résultats (test, 572 posts)

| Modèle | F1-micro | F1-macro | P@1 | R@3 |
|---|---|---|---|---|
| Baseline naïve | 0.149 | 0.009 | 0.133 | 0.272 |
| TF-IDF + LogReg | **0.568** | **0.528** | **0.643** | **0.707** |
| BERT-small | 0.557 | 0.493 | 0.640 | 0.677 |

→ Recommandation : le TF-IDF en production (même qualité, plus léger).

## 7. Ce qu'on a appris

- **BERT collapse** : au 1er essai BERT prédisait juste les fréquences (= baseline). Cause : positifs rares
  (2/50) → plateau « tout prédire bas » + early stopping trop tôt. Fix : biais de la tête initialisé au
  log-odds des fréquences + learning rate de la tête (3e-3) > encodeur (1e-4).
- **DistilBERT** (2× plus gros) testé en validation : ~0.57 aussi → la limite vient des données (titres courts).
- **Tokenizer sklearn** : supprimait `#` et `+` (`c#` → `c`). Motif dédié pour garder `c#`, `c++`, `.net`.

## 8. Pistes si on veut aller plus loin

- NB-SVM comme 2ᵉ modèle ML (lien direct avec le target encoding)
- Seuils par tag au lieu d'un seuil global
- Registre de modèles (MLflow), monitoring, ré-entraînement planifié (voir README §6)

## 9. Mise en ligne et prise en main (fait)

- Repo public : https://github.com/sonygastro/From_poc_to_prod
- Installation pour tous : `requirements.txt` (TF-IDF + API), `requirements-dl.txt` (+ BERT),
  `requirements-dev.txt` (+ tests, notebook) — générés depuis `uv.lock` (`make requirements`)
- uv reste l'outil principal (plus rapide que Poetry, gère la version de Python, format standard)
- CI GitHub Actions, 2 jobs :
  - `test` : lockfile et requirements synchronisés, lint, tests, scores du modèle ML reproduits
  - `docker` : build de l'image + appel réel de l'API (`/health`, `/predict`)
- Vérifié : clone neuf + installation pip seule (Python 3.14) → tests OK, prédictions OK
