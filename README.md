# Estimateur d'annonces immobilières

Projet BUT3, module IA, sujet 9 : **Régression × Sorties structurées**.

Binôme : Lucas Requena et Damien Bretteville

Un LLM lit une annonce immobilière rédigée en texte libre et en extrait les caractéristiques
(type de bien, surface, nombre de pièces, commune, extérieur, terrain, prix affiché) sous forme
d'un JSON conforme à un schéma Pydantic. Ces champs alimentent une régression entraînée sur les
ventes réelles DVF (Territoire de Belfort, Doubs, Haute-Saône, 2021-2024), qui estime le prix du
bien. L'application compare ce prix estimé au prix affiché et signale les annonces sur- ou
sous-évaluées.

## Installation et lancement

Prérequis : Python 3.11 ou plus récent, et une clé API d'un fournisseur compatible OpenAI
(OpenRouter, Mistral, Groq…) ou Ollama en local.

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # Linux / macOS : cp .env.example .env
```

Le fichier `.env` contient trois variables. Il est exclu du dépôt et la clé n'apparaît jamais
dans le code. Configuration utilisée pour nos résultats :

```
LLM_BASE_URL=https://openrouter.ai/api/v1
LLM_API_KEY=votre_cle_ici
LLM_MODEL=mistralai/mistral-small-3.2-24b-instruct
```

Ensuite, dans l'ordre :

```bash
python scripts/telecharger_dvf.py      # fichiers DVF bruts -> data/raw/ (environ 6 Mo)
python scripts/preparer_donnees.py     # nettoyage -> data/ventes.csv, data/communes.csv
python scripts/entrainer_modele.py     # expériences de régression + modèle -> models/
python scripts/evaluer_extraction.py   # évaluation du LLM -> resultats/extraction_*.json
python scripts/evaluer_chaine.py       # impact des erreurs du LLM sur le prix -> resultats/
streamlit run app.py
```

Le modèle est entraîné une seule fois, hors de l'application, puis sauvegardé avec `joblib` :
l'application le charge au démarrage (`st.cache_resource`). Sans clé API, l'application démarre
quand même et le mode « Saisie manuelle » permet d'utiliser la régression seule.

### L'application

- **Estimer une annonce** : on colle une annonce ou on choisit l'une des 30 annonces
  d'exemple, avec ou sans few-shot.
  1. Le JSON renvoyé par le LLM est affiché tel quel, avec les tokens et la durée de l'appel.
     Pour une annonce d'exemple, il est comparé champ par champ à l'annotation. Un formulaire
     pré-rempli permet de corriger les champs avant l'estimation.
  2. La régression estime le prix ; l'application affiche l'écart avec le prix affiché, la
     fourchette « dans la norme » et le verdict.
- **Le modèle de régression** : les deux expériences de régression et la justification du seuil.
- **Évaluation de l'extraction** : exactitude par champ et par difficulté, coût, erreurs
  détaillées, impact sur le prix.

## Données

### Ventes immobilières : DVF géolocalisées

- Source : « Demandes de valeurs foncières géolocalisées », data.gouv.fr,
  <https://www.data.gouv.fr/datasets/demandes-de-valeurs-foncieres-geolocalisees>
- Licence : **Licence Ouverte (Etalab)**, avec deux conditions particulières :
  interdiction de ré-identifier les personnes, et interdiction d'exposer les données à
  l'indexation des moteurs de recherche.
- Périmètre : départements 90, 25 et 70, années 2021 à 2024. 266 514 lignes brutes,
  soit 85 394 mutations, réduites à **43 503 ventes** d'un seul logement.

Pour respecter ces conditions, `data/raw/` et `data/ventes.csv` (une ligne par vente) ne sont
**pas versionnés** : ils se régénèrent avec les scripts. `data/communes.csv` est versionné car il
ne contient que des agrégats par commune. Aucune adresse ni aucun identifiant de parcelle n'est
conservé.

Filtres de `scripts/preparer_donnees.py` (lignes retirées) :

| Filtre | Retirées | Raison |
|---|---|---|
| nature de mutation autre que « Vente » | 3 764 | VEFA, adjudications, échanges : prix non comparables |
| valeur foncière manquante | 175 | pas de cible |
| mutation avec un local commercial ou industriel | 4 755 | le prix inclut ce local |
| mutation sans appartement ni maison | 27 642 | terrains nus, garages seuls |
| mutation avec plusieurs logements | 3 586 | prix global pour plusieurs biens |
| surface bâtie nulle ou absente | 7 | |
| coordonnées absentes | 548 | |
| surface hors 10 à 400 m² | 34 | valeurs aberrantes |
| prix inférieur à 15 000 € | 526 | cessions symboliques |
| prix au m² hors 300 à 8 000 € | 592 | valeurs aberrantes |
| terrain supérieur à 2 ha | 216 | ventes agricoles |
| nombre de pièces nul ou absent | 46 | |

### Annonces

Les 30 annonces de `data/annonces.jsonl` ont été **rédigées par nous** dans des communes réelles
de la zone, puis annotées à la main avec les valeurs attendues. 10 sont faciles, 10 de difficulté
moyenne (T4, « 3 chambres + séjour », surface écrite en lettres, majuscules…) et 10 pièges
(commune voisine citée, garage à ne pas compter, deux prix, prix absent, commune absente,
surface absente…). Le champ `note` décrit chaque piège.

## Rôle de chaque notion

Les deux notions sont indispensables : **le LLM prépare les données du modèle**. La régression a
besoin de variables propres et typées, alors qu'une annonce est du texte libre. La sortie
structurée fait le lien entre les deux.

```
 Annonce (texte libre)
        │
        ▼
 LLM + sortie structurée          schéma Pydantic `Annonce`, temperature = 0
        │  JSON validé (corrigeable à la main)
        ▼
 Régression XGBoost  ◄─── entraînée sur 43 503 ventes DVF
        │  prix estimé
        ▼
 Prix affiché / prix estimé hors de [0,62 ; 1,50]  →  sur-évaluée / sous-évaluée
```

### Sorties structurées (`src/extraction.py`)

Le schéma impose un type à chaque champ :

- `Literal` pour les catégories (`type_bien`, `exterieur`) : le LLM ne peut pas inventer une
  catégorie que la régression ne connaît pas ;
- `Optional` **sans valeur par défaut** pour les autres champs : chaque champ est obligatoire dans
  la réponse, mais peut valoir `null`. Le LLM a donc une façon légitime de dire « pas dans
  l'annonce » au lieu d'inventer une valeur ;
- les `description` des champs font partie du JSON Schema envoyé au modèle. Elles portent les
  règles métier : T3 = 3 pièces, chambres + 1, ares → m², surface habitable ≠ terrain.

L'appel utilise `client.chat.completions.parse(..., response_format=Annonce, temperature=0)`.
`temperature=0` rend l'extraction reproductible. `max_tokens=600` et un délai d'expiration
évitent qu'un modèle reste bloqué (voir les limites).

### Régression (`scripts/entrainer_modele.py`, `src/modele.py`)

- **Variables** : type de bien, surface, pièces, terrain, latitude et longitude de la commune,
  département, et prix au m² médian de la commune. Cette médiane est calculée **sur le train
  uniquement**, pour éviter une fuite.
- **Cible** : log(prix). Les prix sont très asymétriques ; le log fait apprendre une erreur
  relative (se tromper de 20 000 € compte davantage sur un studio que sur une grande maison).
  Les métriques sont recalculées en euros.
- **Découpage temporel** : apprentissage sur 2021-2023 et test sur 2024, comme dans l'usage réel
  où l'on estime des biens postérieurs aux données. Un découpage aléatoire mélangerait les
  années et serait trop optimiste.
- Après l'évaluation, le modèle retenu est ré-entraîné sur 2021-2024 avant d'être sauvegardé.
- Le LLM fournit une commune, que `src/modele.py` convertit en coordonnées via
  `data/communes.csv`, sans tenir compte des accents, de la casse ni des tirets. Une commune
  inconnue provoque un message d'erreur clair plutôt qu'une estimation fausse.

## Résultats des expériences

### Régression, expérience 1 : trois modèles (test : 9 306 ventes de 2024)

| Modèle | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| Baseline : prix au m² médian de la commune × surface | 47 071 € | 67 798 € | 0,530 | 39,6 % |
| Ridge (one-hot, log, standardisation) | 44 921 € | 64 932 € | 0,569 | 36,4 % |
| **XGBoost** (max_depth = 8) | **39 478 €** | **58 630 €** | **0,649** | **31,0 %** |

XGBoost est retenu pour sa MAE la plus faible. Il ne bat la baseline que de 16 % : la commune
et la surface expliquent déjà l'essentiel du prix. Par type de bien, toujours avec XGBoost :

| | MAE | R² | MAPE |
|---|---|---|---|
| Appartements | 26 715 € | 0,70 | 25,4 % |
| Maisons | 49 666 € | 0,58 | 35,5 % |

Les maisons sont nettement plus difficiles à estimer : leur état, l'année de construction et la
qualité du terrain varient beaucoup et sont absents de DVF.

### Régression, expérience 2 : profondeur des arbres XGBoost

Protocole : apprentissage sur 2021-2022, **validation sur 2023**. Le test 2024 n'est pas
utilisé pour ce choix.

| max_depth | MAE train | MAE validation |
|---|---|---|
| 2 | 39 252 € | 43 205 € |
| 4 | 35 737 € | 41 577 € |
| 6 | 31 095 € | 40 739 € |
| **8** | 24 406 € | **40 593 €** |
| 10 | 17 440 € | 40 729 € |

À mesure que la profondeur augmente, l'erreur d'apprentissage est divisée par plus de deux alors
que l'erreur de validation ne gagne qu'environ 6 %, puis remonte : c'est le **surapprentissage**.
Au-delà de 6, le gain est négligeable.

### Seuil du verdict

On ne peut pas dire qu'une annonce est « trop chère » si l'écart est du même ordre que l'erreur
habituelle du modèle. Sur le test 2024, 80 % des ventes ont un prix réel compris entre
**0,62 et 1,50 fois** le prix estimé. Une annonce est donc dite :

- sur-évaluée si prix affiché > 1,50 × estimation ;
- sous-évaluée si prix affiché < 0,62 × estimation ;
- dans la norme sinon.

Cette fourchette est large, et c'est voulu : elle montre honnêtement l'incertitude du modèle. Un
seuil fixe de ±20 %, notre premier choix, signalait beaucoup d'annonces normales.

### Sorties structurées : zero-shot contre few-shot, et deux tailles de modèle

Évaluation sur les 30 annonces annotées (`scripts/evaluer_extraction.py`). Un nombre est compté
juste à ±5 % près, et une commune après normalisation. Les modèles ont été appelés via OpenRouter.

| | Mistral Small 3.2 (24B) zero-shot | Mistral Small 3.2 few-shot | Llama 3.1 8B zero-shot | Llama 3.1 8B few-shot |
|---|---|---|---|---|
| type_bien | 100 % | 100 % | 100 % | 100 % |
| surface_m2 | 100 % | 100 % | 100 % | 100 % |
| nb_pieces | 93,3 % | 93,3 % | 90,0 % | 93,3 % |
| commune | 100 % | 100 % | 93,3 % | 96,7 % |
| code_postal | 96,7 % | 100 % | 86,7 % | 93,3 % |
| exterieur | 96,7 % | 100 % | 93,3 % | 100 % |
| surface_terrain_m2 | 100 % | 100 % | 96,7 % | 100 % |
| prix_annonce | 100 % | 100 % | 100 % | 100 % |
| JSON valides | 100 % | 100 % | 100 % | 100 % |
| **Annonces entièrement justes** | **86,7 %** | **93,3 %** | **70,0 %** | **83,3 %** |
| dont annonces pièges | 90 % | 100 % | 60 % | 70 % |
| Tokens d'entrée par annonce | 201 | 627 | 246 | 671 |
| Durée moyenne par annonce | 2,0 s | 1,9 s | 0,8 s | 0,8 s |

Ce qu'on en retient :

- **Le few-shot améliore les deux modèles**, surtout le petit (70 % → 83 % d'annonces
  entièrement justes). Il coûte environ **3 fois plus de tokens d'entrée** : les 3 exemples sont
  renvoyés à chaque appel. Pour 30 annonces, la facture reste de l'ordre du centime.
- **Le gros modèle est plus fiable sur les pièges.** Llama 8B invente une commune quand il n'y en
  a pas (« Nord Franche-Comté »), devine un code postal non écrit (« 25400 »), tronque
  « MORTEAU » en « Mortea » et prend le garage de 18 m² pour un terrain.
- **Un JSON valide n'est pas un JSON juste.** Les 4 configurations produisent 100 % de JSON
  conformes au schéma, mais Llama renvoie parfois la *chaîne* `"null"` ou `"aucun"` comme code
  postal : le schéma garantit le type (une chaîne), pas le sens.
- **L'erreur la plus fréquente est le comptage des pièces** (« salon + salle à manger
  + 3 chambres = 5 ») : c'est une règle métier que le LLM n'applique pas toujours. Le few-shot
  corrige certains cas, mais en a cassé un autre : Mistral compte 5 pièces au lieu de 4 pour
  l'annonce 13 après avoir vu l'exemple « 4 chambres → 5 pièces ».

### Chaîne complète : les erreurs du LLM changent-elles le prix ?

`scripts/evaluer_chaine.py` estime chaque annonce deux fois : à partir des champs annotés à la
main, et à partir des champs extraits par le LLM.

| Extraction | Annonces estimables | Prix identique | Écart max | Verdicts identiques |
|---|---|---|---|---|
| Mistral Small few-shot | 28 / 28 | 26 | 2,8 % | 27 / 27 |
| Llama 8B zero-shot | 27 / 28 | 24 | 6,8 % | 26 / 26 |

Les erreurs d'extraction restantes ont **peu d'effet sur le prix** : une erreur sur le nombre de
pièces décale l'estimation de 1 à 7 %, car le modèle s'appuie surtout sur la surface et la
commune. Les erreurs graves sont bloquées en amont : une commune inventée est inconnue de
`data/communes.csv`, donc l'estimation est refusée avec un message, au lieu d'un prix faux.
Les annonces 24 (pas de commune) et 25 (pas de surface) sont refusées pour la même raison,
ce qui est le comportement attendu.

Les verdicts sur les annonces de démonstration sont cohérents : l'annonce 27 (T2 de 45 m² à
210 000 € à Montbéliard) et l'annonce 20 (duplex à Vesoul) sont signalées sur-évaluées. L'annonce
28 (maison de 150 m² à Belfort à 69 000 €) est signalée sous-évaluée, alors que le texte précise
« travaux à prévoir » : le modèle ne peut pas le savoir (voir les limites).

### Remplacer le LLM par des modèles décisionnels : Jev 1.14 + Clairic

Un **modèle décisionnel** (« System One ») ne génère pas de texte. Il reçoit un état (ici le texte
de l'annonce) et des questions typées, et il rend une réponse typée avec une probabilité. Il ne
peut pas produire une valeur hors du type demandé. Nous en combinons deux, appelés en parallèle
via les endpoints `alpha` d'OpenRouter (`src/decision.py`) :

- **Jev 1.14** (TypeSafe AI, `/api/alpha/decisions`) décide les champs à choix : `type_bien`
  et `exterieur`, avec une question `choice` par champ ;
- **Clairic** (Cloudflare, `/api/alpha/extractions`) extrait les champs libres : surface, pièces,
  commune, code postal, terrain et prix. Chaque valeur vient avec sa position dans le texte et
  `p_null`, la probabilité que l'information soit absente. Au-dessus de 0,5, le champ vaut `null`.

Les consignes de chaque champ sont les `description` du schéma Pydantic `Annonce`. La sortie est
validée par le même schéma : le reste de l'application ne change pas. Dans l'application, cette
option s'appelle « Jev 1.14 + Clairic » dans la liste des modèles.

| | Mistral Small 3.2 few-shot | Jev 1.14 + Clairic |
|---|---|---|
| Annonces entièrement justes | 93,3 % | **100 %** |
| dont annonces pièges | 100 % | **100 %** |
| JSON valides | 100 % | 100 % |
| Tokens d'entrée par annonce | 627 | 1 744 |
| Tokens de sortie | payants | gratuits |
| Coût par annonce | ≈ 0,00006 $ | ≈ 0,00015 $ |
| Durée moyenne | 1,9 s | 2,4 s |
| Chaîne complète : écart max de prix | 2,8 % | **0 %** (28 / 28 prix identiques) |

Ce qu'on en retient :

- Sur nos 30 annonces, les modèles décisionnels ne font **aucune erreur**, même sur le comptage
  des pièces, l'erreur la plus fréquente des LLM. Le type de sortie est garanti par construction :
  Jev ne peut répondre qu'une des options proposées.
- Ce n'est **pas moins cher** ici : les deux appels envoient le texte et les consignes de tous
  les champs. Le coût reste de l'ordre de 0,0002 centime par annonce.
- L'endpoint `alpha` est récent. Pendant nos tests, un appel sur 30 environ restait bloqué : un
  délai de 20 s et un nouvel essai automatique corrigent le problème.
- 30 annonces écrites par nous restent un petit échantillon : 100 % ici ne veut pas dire
  « jamais d'erreur ».

## Limites constatées

- **DVF ne décrit pas l'état du bien.** L'annonce 28 (« travaux à prévoir ») est jugée
  sous-évaluée parce que le modèle ignore l'état, le DPE, l'étage, l'ascenseur, le parking.
  C'est aussi pourquoi les maisons sont mal estimées (MAPE de 35 %).
- **Le champ `exterieur` n'est presque pas utilisé par la régression.** DVF ne connaît ni balcon
  ni terrasse ; seul « jardin » sert, pour imputer un terrain médian (880 m²) à une maison dont
  le terrain n'est pas précisé. L'extraire reste utile pour l'affichage et la correction manuelle.
- **Prix de vente ≠ prix d'annonce.** Le modèle apprend des prix de vente, souvent plus bas que
  les prix affichés après négociation. Un léger biais « sur-évalué » est donc attendu.
- **Localisation à la commune.** On utilise le centre de la commune, pas l'adresse : les écarts
  entre quartiers de Besançon ou de Belfort ne sont pas captés.
- **Zone limitée.** Seules les 1 182 communes du 90, du 25 et du 70 ayant eu au moins une vente
  sont reconnues. Pour une commune de moins de 5 ventes, on utilise la médiane du département.
- **Évolution du marché.** Le test 2024 subit l'évolution des prix depuis 2023. Le modèle
  sauvegardé inclut 2024, mais pas l'évolution ultérieure.
- **Annonces rédigées par nous.** Elles sont peu nombreuses (30) et plus « propres » que de
  vraies annonces : l'exactitude mesurée est sans doute optimiste. Avec 30 annonces, une seule
  annonce fait varier un pourcentage de 3,3 points ; les écarts entre zero-shot et few-shot
  restent donc indicatifs.
- **Fiabilité des fournisseurs de LLM.** Pendant nos essais, `mistral-small-24b-instruct-2501`
  a renvoyé des erreurs 429 en continu (le fournisseur était saturé), et Gemma 3 12B a généré du
  texte jusqu'à la limite de tokens sans fermer son JSON. D'où le délai d'expiration, le plafond
  de tokens et l'erreur `ExtractionErreur` affichée dans l'application.
- **Le few-shot n'est pas gratuit.** Il triple les tokens d'entrée, et un exemple mal choisi peut
  induire une erreur (annonce 13).

## Organisation du code

```
app.py                         interface Streamlit
src/llm.py                     client OpenAI-compatible, relances sur 429
src/extraction.py              schéma Annonce, prompt, exemples few-shot, extraire()
src/decision.py                extraction sans LLM : Jev 1.14 (choix) + Clairic (valeurs), API OpenRouter alpha
src/modele.py                  chargement du modèle, commune -> coordonnées, predire_prix(), verdict()
scripts/telecharger_dvf.py     téléchargement DVF
scripts/preparer_donnees.py    nettoyage DVF
scripts/entrainer_modele.py    expériences de régression et sauvegarde du modèle
scripts/evaluer_extraction.py  évaluation du LLM sur les annonces annotées
scripts/evaluer_chaine.py      impact des erreurs d'extraction sur le prix
data/annonces.jsonl            30 annonces rédigées et annotées
data/communes.csv              agrégats par commune
models/resultats_regression.json, resultats/*.json   résultats des expériences
```
