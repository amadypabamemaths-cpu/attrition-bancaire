# Démonstrateur : détection de l'attrition de la clientèle bancaire

Application Streamlit du chapitre 5 du mémoire. Elle utilise le modèle final des notebooks 02 et 03 :
Gradient Boosting optimisé, calibré (isotonique), avec un seuil d'alerte de 20 % et des explications SHAP.

## Contenu du dossier

| Fichier | Rôle |
|---|---|
| `app.py` | L'application (4 pages) |
| `attrition_utils.py` | Préparation des données, explications SHAP, niveaux de risque et pistes d'action |
| `entrainer_modele.py` | Entraîne le modèle et crée `modele_attrition.joblib` |
| `clients_demo.csv` | Les 2 026 clients du jeu de test, jamais vus pendant l'entraînement |
| `BankChurners.csv` | Le jeu de données d'origine, qui sert à entraîner le modèle |
| `.streamlit/config.toml` | Thème de l'application (couleurs, police IBM Plex Sans) |
| `logo.svg` | Logo affiché en haut de la barre latérale |
| `.gitignore` | Fichiers à ne pas envoyer sur GitHub (environnement, modèle généré) |
| `captures/` | Captures d'écran des 4 pages |

## Installation et lancement

Dans un terminal (par exemple celui de VS Code), depuis ce dossier :

```
python -m venv .venv
.venv\Scripts\activate              (macOS / Linux : source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre dans le navigateur à l'adresse http://localhost:8501.

**Au premier lancement, l'application entraîne elle-même le modèle** (environ 1 minute) et l'enregistre dans
`modele_attrition.joblib`. Les lancements suivants sont immédiats. Elle le recrée aussi automatiquement si le fichier
a été produit avec une autre version de scikit-learn : un fichier `.joblib` ne se recharge de façon fiable qu'avec la
version qui l'a créé. Le modèle est identique à celui des notebooks : seuil de 0,199 et PR-AUC de 0,965 sur le test.

On peut aussi l'entraîner à part avec `python entrainer_modele.py BankChurners.csv`.

## Mise en ligne (Streamlit Community Cloud)

Ce dossier est prêt à être déposé tel quel dans un dépôt GitHub et déployé sur share.streamlit.io, avec `app.py`
comme fichier principal et Python 3.12. Le modèle est entraîné sur le serveur au premier démarrage.
Vérifiez que le dossier `.streamlit` est bien envoyé sur GitHub : sans lui, l'application fonctionne mais perd son thème.

## Les quatre pages

1. **Portefeuille** : nombre de clients en alerte, départs attendus, dimensionnement d'une campagne
   (« si l'équipe contacte 10 % des clients, quelle part des départs couvre-t-elle ? ») et liste des clients
   à contacter, téléchargeable en CSV.
2. **Fiche client** : probabilité de départ, niveau de risque, explication SHAP du score et pistes d'action.
3. **Simulation** : on modifie les caractéristiques d'un client et on observe l'effet sur son risque.
4. **À propos du modèle** : performances sur le test, hypothèses et limites.

On peut importer un autre fichier CSV au format BankChurners dans la barre latérale. La colonne `Attrition_Flag` est
facultative : si elle est présente, l'application compare les alertes au statut réel.

## Scénario pour la soutenance (environ 3 minutes)

1. **Portefeuille** : 371 clients en alerte sur 2 026. Le contrôle avec le statut réel montre que 305 des 325 clients
   partis sont détectés. Avec le curseur à 10 %, l'équipe couvre environ 62 % des départs réels.
2. **Fiche client** : ouvrir le premier client de la liste. Le graphique montre pourquoi il est signalé
   (peu de transactions, aucun solde renouvelable, un seul produit…) et les pistes d'action proposées.
3. **Simulation** : le client sélectionné par défaut (n° 770721858) a un risque de 20,1 %, juste au-dessus du seuil.
   Passer le nombre de produits détenus de 3 à 4, puis cliquer sur « Calculer » : le risque tombe à **4,4 %**.
   C'est l'illustration de la vente croisée comme levier de fidélisation.
4. **À propos** : rappeler les limites (données publiques, absence de dates, coûts hypothétiques).

## Limites

Le modèle est entraîné sur un jeu de données public. Il doit être ré-entraîné et validé sur les données de
l'institution avant tout usage réel. Les pistes d'action sont des règles indicatives. Une simulation montre ce
que prédit le modèle, pas l'effet causal garanti d'une action.
