# Contrat d'interfaces (interne, pour coordonner le travail)

Projet : sujet 9 « Estimateur d'annonces immobilières » (Régression × Sorties structurées).
Zone : Territoire de Belfort (90), Doubs (25), Haute-Saône (70), ventes DVF 2021-2024.
Python : `.venv/Scripts/python` (Windows). Paquets : pandas, scikit-learn, xgboost, openai, pydantic, python-dotenv, streamlit, joblib.

## Arborescence et propriétaires

| Fichier | Propriétaire |
|---|---|
| `scripts/telecharger_dvf.py`, `data/raw/` | (fait) |
| `scripts/preparer_donnees.py`, `scripts/entrainer_modele.py`, `src/modele.py`, `data/ventes.csv`, `data/communes.csv`, `models/` | Agent A |
| `src/llm.py`, `src/extraction.py`, `src/__init__.py` | Agent B |
| `data/annonces.jsonl`, `scripts/evaluer_extraction.py` | Agent C |
| `app.py`, `README.md`, `requirements.txt`, `.gitignore`, `.env.example` | Agent D |

## `src/extraction.py` (Agent B)

```python
from typing import Literal, Optional
from pydantic import BaseModel, Field

class Annonce(BaseModel):
    type_bien: Literal["Appartement", "Maison"]
    surface_m2: Optional[float]          # surface habitable
    nb_pieces: Optional[int]             # pièces principales (T3 => 3)
    commune: Optional[str]               # nom de la commune, ex. "Belfort"
    code_postal: Optional[str]           # ex. "90000", None si absent
    exterieur: Literal["aucun", "balcon", "terrasse", "jardin"]
    surface_terrain_m2: Optional[float]  # terrain, None si non indiqué
    prix_annonce: Optional[float]        # prix affiché en euros, None si absent

def extraire(texte: str, few_shot: bool = False, modele: str | None = None) -> Annonce: ...
```

## `src/modele.py` (Agent A)

```python
def charger_modele(): ...            # charge models/modele_prix.joblib (+ métadonnées)
def predire_prix(annonce) -> float:  # annonce : objet Annonce (ou dict mêmes champs) -> prix estimé en euros
def verdict(prix_annonce: float, prix_estime: float) -> str:
    # "sur-évaluée" / "dans la norme" / "sous-évaluée" ; seuil documenté (ex. ±20 %)
def communes_connues() -> list[str]
```
`predire_prix` gère lui-même la conversion commune -> coordonnées (via `data/communes.csv`) et lève `ValueError` avec un message clair si la commune est inconnue ou si la surface manque.

## `data/annonces.jsonl` (Agent C)

Une ligne JSON par annonce : `{"id": 1, "texte": "...", "attendu": {<champs de Annonce>}}`.
