# Mise en place du déploiement sur Render

Étapes à faire une seule fois, à la main, par le mainteneur (ticket #12). Tant qu'elles ne sont pas
faites, le job `deploy` de la CI est ignoré avec un avertissement, et la CI de `main` reste verte.

À la fin, chaque push sur `main` dont les jobs `test` et `docker` passent déclenche un déploiement.
La CI attend ensuite que l'URL publique annonce, sur `/health`, la version de production écrite dans
`models/franklin_kalfadang_tfidf_logreg/PRODUCTION`.

## 1. Créer le compte Render

1. Aller sur <https://render.com> et cliquer sur **Get Started**.
2. S'inscrire **avec GitHub** (compte `sonygastro`). Le dépôt sera ainsi directement accessible.
3. Si Render demande une carte bancaire, s'arrêter et passer au **Plan B** en bas de page.

## 2. Créer le service web

1. Dans le tableau de bord : **New** → **Web Service**.
2. Choisir le dépôt `sonygastro/From_poc_to_prod`. S'il n'apparaît pas, cliquer sur
   **Configure GitHub App** et donner l'accès à ce dépôt.
3. Remplir :

   | Champ | Valeur |
   |---|---|
   | Name | `so-tagger` (le nom donne l'URL : `https://so-tagger.onrender.com`, ou avec un suffixe s'il est pris) |
   | Language / Runtime | **Docker** (Render détecte le `Dockerfile` à la racine) |
   | Branch | `main` |
   | Region | **Frankfurt (EU Central)** |
   | Instance Type | **Free** |

4. Dans **Advanced** :
   - **Health Check Path** : `/health`
   - **Auto-Deploy** : **Off** (ou **No**). C'est la CI qui déclenche, seulement après les tests.
   - Ne pas définir `PORT` : Render le fournit, et l'image écoute dessus.
5. Cliquer sur **Deploy Web Service**. Le premier déploiement part tout de suite. Attendre qu'il
   passe à **Live**, puis ouvrir `https://<nom>.onrender.com/health` : la réponse doit contenir
   `"version": "20261207-101612"` (ou la version de production actuelle).
6. Noter l'URL publique du service, affichée en haut de sa page (`https://<nom>.onrender.com`).

## 3. Ajouter le Deploy Hook en secret GitHub

1. Dans Render, page du service → **Settings** → **Deploy Hook** : copier l'URL
   (`https://api.render.com/deploy/srv-…?key=…`). Elle permet à n'importe qui de déclencher un
   déploiement : elle ne doit apparaître nulle part ailleurs que dans le secret.
2. Dans GitHub : **Settings** du dépôt → **Secrets and variables** → **Actions** → onglet **Secrets** →
   **New repository secret**.
   - Name : `RENDER_DEPLOY_HOOK_URL`
   - Secret : l'URL copiée

   Ou en ligne de commande (l'URL est demandée sans être affichée) : `gh secret set RENDER_DEPLOY_HOOK_URL`

## 4. Ajouter l'URL publique en variable de dépôt, et dans le README

1. Même page GitHub, onglet **Variables** → **New repository variable**.
   - Name : `RENDER_PUBLIC_URL`
   - Value : `https://<nom>.onrender.com` (sans `/` final)

   Ou : `gh variable set RENDER_PUBLIC_URL --body https://<nom>.onrender.com`
2. Dans `README.md`, section « Application en ligne », remplacer l'emplacement marqué
   « *URL à venir* » par l'URL, puis merger ce changement sur `main` par une PR.

## 5. Vérifier

Le merge de l'étape 4 est un push sur `main`. Dans l'onglet **Actions**, le run CI de ce commit doit
montrer le job `deploy` en succès, avec dans ses logs :

```text
https://<nom>.onrender.com/health: 20261207-101612
https://<nom>.onrender.com serves version 20261207-101612
```

Pour relancer sans nouveau commit : **Actions** → le dernier run sur `main` → **Re-run all jobs**.

## Plan B : Railway

Si Render exige une carte bancaire : créer un compte sur <https://railway.com> avec GitHub, puis
**New Project** → **Deploy from GitHub repo** → ce dépôt. Railway utilise le même `Dockerfile` et fournit
`PORT`. Dans les réglages du service, désactiver le déploiement automatique, définir le health check
sur `/health` et générer un domaine public. Le job `deploy` attend une URL à appeler en `POST` pour
déclencher un déploiement : l'adapter au mécanisme de Railway avant de remplir le secret.
