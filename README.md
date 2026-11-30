# Estimateur d'annonces immobilières

Projet BUT3 — module IA, sujet 9 : **Régression × Sorties structurées**.

Binôme : …

Un LLM lit une annonce immobilière rédigée en texte libre et en extrait les caractéristiques
(surface, nombre de pièces, commune, type de bien, extérieur, prix affiché) sous forme d'un
JSON conforme à un schéma Pydantic. Ces champs alimentent une régression entraînée sur les
ventes réelles DVF (Territoire de Belfort, Doubs, Haute-Saône, 2021-2024), qui estime le prix
du bien. L'application compare ce prix estimé au prix affiché et signale les annonces
sur-évaluées ou sous-évaluées.

## Installation et lancement

Prérequis : Python 3.11+ et une clé API d'un fournisseur compatible OpenAI (par ex. Mistral).

```bash
# 1. Environnement virtuel
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 2. Dépendances
pip install -r requirements.txt

# 3. Configuration du LLM : copier le modèle puis renseigner la clé
cp .env.example .env        # Windows : copy .env.example .env
```

Le fichier `.env` contient trois variables (il n'est jamais versionné) :

```
LLM_BASE_URL=https://api.mistral.ai/v1
LLM_API_KEY=votre_cle_ici
LLM_MODEL=ministral-8b-latest
```

Puis, dans l'ordre :

```bash
python scripts/telecharger_dvf.py      # télécharge les fichiers DVF dans data/raw/
python scripts/preparer_donnees.py     # nettoie -> data/ventes.csv, data/communes.csv
python scripts/entrainer_modele.py     # entraîne et compare les modèles -> models/
python scripts/evaluer_extraction.py   # évalue l'extraction LLM -> resultats/extraction_*.json
streamlit run app.py                   # lance l'interface
```

Sans clé API, l'application démarre quand même : le mode « Saisie manuelle » permet de
tester la régression en saisissant les caractéristiques à la main.

### L'application

- **Estimer une annonce** : on colle une annonce (ou on choisit un exemple de
  `data/annonces.jsonl`), on coche éventuellement « few-shot », puis :
  1. *Étape 1* : le JSON extrait par le LLM est affiché tel quel, avec les tokens consommés et
     la durée de l'appel. Un formulaire pré-rempli permet de corriger les champs à la main.
  2. *Étape 2* : la régression estime le prix ; l'appli affiche l'écart en % avec le prix
     affiché et le verdict (sur-évaluée / dans la norme / sous-évaluée).
- **Le modèle de régression** : métriques (MAE, RMSE, R², MAPE) des modèles comparés.
- **Évaluation de l'extraction** : précision du LLM, champ par champ, en zero-shot et few-shot.

## Données

### Ventes immobilières : DVF géolocalisées

- Source : « Demandes de valeurs foncières géolocalisées », data.gouv.fr —
  <https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres-geolocalisees>
- Licence : **Licence Ouverte (Etalab)**, avec des **conditions particulières** :
  - interdiction de chercher à **ré-identifier les personnes** concernées par les ventes ;
  - interdiction d'**exposer les données à l'indexation par les moteurs de recherche**.
- Périmètre retenu : départements 90, 25 et 70, années 2021 à 2024, ventes d'appartements et
  de maisons.

Conséquences pour le dépôt (voir `.gitignore`) :

- `data/raw/` (fichiers bruts) **n'est pas versionné** : publier ces fichiers sur un dépôt public
  les exposerait à l'indexation.
- `data/ventes.csv` (ventes nettoyées) **n'est pas versionné non plus** : il s'agit toujours de
  données DVF à la maille de la transaction (date, prix, coordonnées), donc soumises aux mêmes
  conditions, et il se régénère en une commande (`python scripts/preparer_donnees.py`).
- `data/communes.csv` (une ligne par commune : nom, coordonnées, agrégats) est versionné : il ne
  contient plus aucune transaction individuelle.
- Le modèle entraîné (`models/*.joblib`) est régénérable et n'est pas versionné ; ses métriques
  (`models/resultats_regression.json`) le sont.

### Annonces

Les annonces de `data/annonces.jsonl` ont été **rédigées par nous** (pas de scraping de sites
d'annonces) et annotées à la main avec les valeurs attendues, pour évaluer l'extraction.

## Rôle de chaque notion

Les deux notions du sujet ne sont pas juxtaposées : **le LLM prépare les données du modèle**.
La régression a besoin de variables propres et typées ; une annonce est du texte libre. La
sortie structurée (schéma Pydantic) fait le pont entre les deux.

```
 Annonce (texte libre)
        │
        ▼
 ┌───────────────────────────┐
 │ LLM + sortie structurée   │  schéma Pydantic `Annonce`
 │ (zero-shot / few-shot)    │  type_bien, surface_m2, nb_pieces, commune,
 └───────────────────────────┘  code_postal, exterieur, surface_terrain_m2, prix_annonce
        │  JSON validé (corrigeable à la main dans l'appli)
        ▼
 ┌───────────────────────────┐      ┌──────────────────────────────┐
 │ Régression (prix de vente)│ ◄─── │ Entraînement sur DVF 2021-24 │
 │ commune -> coordonnées    │      │ (90, 25, 70)                 │
 └───────────────────────────┘      └──────────────────────────────┘
        │  prix estimé
        ▼
 Comparaison au prix affiché  ->  verdict : sur-évaluée / dans la norme / sous-évaluée
```

- **Sorties structurées** : forcer le LLM à répondre dans un format validé (types, valeurs
  autorisées, champs optionnels) pour que sa sortie soit directement exploitable par du code.
- **Régression** : apprendre la relation entre caractéristiques du bien et prix de vente à partir
  de ventes réelles, et la mesurer sur un jeu de test (MAE, RMSE, R², MAPE).

## Résultats des expériences

> Tableaux à compléter avec les sorties de `scripts/entrainer_modele.py` et
> `scripts/evaluer_extraction.py`. Aucun chiffre n'est inventé ici.

### Régression (jeu de test)

| Modèle | MAE (€) | RMSE (€) | R² | MAPE (%) |
|---|---|---|---|---|
| Baseline (prix/m² médian de la commune) | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER |
| Régression linéaire | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER |
| Random Forest | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER |
| XGBoost | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER | À COMPLÉTER |

Modèle retenu : À COMPLÉTER (justification : …).

### Extraction par le LLM (annonces annotées)

| Champ | Exactitude zero-shot | Exactitude few-shot |
|---|---|---|
| type_bien | À COMPLÉTER | À COMPLÉTER |
| surface_m2 | À COMPLÉTER | À COMPLÉTER |
| nb_pieces | À COMPLÉTER | À COMPLÉTER |
| commune | À COMPLÉTER | À COMPLÉTER |
| code_postal | À COMPLÉTER | À COMPLÉTER |
| exterieur | À COMPLÉTER | À COMPLÉTER |
| surface_terrain_m2 | À COMPLÉTER | À COMPLÉTER |
| prix_annonce | À COMPLÉTER | À COMPLÉTER |
| **Annonces entièrement correctes** | À COMPLÉTER | À COMPLÉTER |
| Tokens moyens / annonce | À COMPLÉTER | À COMPLÉTER |
| Durée moyenne / annonce (s) | À COMPLÉTER | À COMPLÉTER |

Modèle LLM utilisé : À COMPLÉTER.

### Chaîne complète

Impact des erreurs d'extraction sur le prix estimé (prix estimé à partir des champs extraits
vs à partir des champs annotés) : À COMPLÉTER.

## Limites

Limites pressenties, **à confirmer** par les expériences :

- **Variables absentes de DVF** : pas de balcon/terrasse, pas d'état du bien, pas de DPE, pas
  d'étage. L'extérieur extrait par le LLM ne peut donc pas (ou mal) être exploité par la
  régression ; une partie de la variance des prix restera inexpliquée.
- **Prix de vente ≠ prix d'annonce** : la régression apprend des prix de vente réels
  (après négociation), alors qu'on la compare à des prix affichés, structurellement plus
  élevés. Le seuil du verdict doit en tenir compte.
- **Zone limitée** : 3 départements seulement ; une commune hors zone, ou trop peu
  représentée dans DVF, ne peut pas être estimée de façon fiable.
- **Période 2021-2024** : les prix ont évolué sur la période (hausse puis baisse des taux) ;
  une annonce actuelle peut s'en écarter.
- **Hallucinations du LLM** : champ inventé (surface, commune), confusion surface habitable /
  terrain, pièces / chambres, prix au m² / prix total. La correction manuelle dans l'appli
  et l'évaluation sur annonces annotées servent à les détecter.
- **Annonces rédigées par nous** : peu nombreuses et possiblement plus « propres » que des
  annonces réelles ; l'évaluation de l'extraction est donc optimiste.

## Reste à faire

- [ ] Exécuter la chaîne complète (téléchargement, préparation, entraînement, évaluation).
- [ ] Compléter les tableaux de résultats ci-dessus avec les vrais chiffres.
- [ ] Choisir et justifier le modèle de régression retenu.
- [ ] Justifier le seuil du verdict (écart prix d'annonce / prix de vente observé).
- [ ] Mesurer l'effet du few-shot (exactitude, tokens, durée) et conclure.
- [ ] Mesurer l'impact des erreurs d'extraction sur le prix estimé.
- [ ] Confirmer ou infirmer chaque limite pressentie, avec exemples à l'appui.
- [ ] Ajouter des annonces « difficiles » (informations manquantes, ambiguës, hors zone).
- [ ] Relire l'appli : messages d'erreur, cas commune inconnue / surface manquante.
- [ ] Renseigner les noms du binôme.
