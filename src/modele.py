from __future__ import annotations

import math
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
FICHIER_MODELE = RACINE / "models" / "modele_prix.joblib"
FICHIER_COMMUNES = RACINE / "data" / "communes.csv"

SEUIL_VERDICT = 0.20

MIN_VENTES_COMMUNE = 5

FEATURES = [
    "type_local", "surface_reelle_bati", "nombre_pieces_principales", "surface_terrain",
    "latitude", "longitude", "code_departement", "prix_m2_commune",
]


def calculer_references_prix_m2(ventes: pd.DataFrame) -> dict:
    prix_m2 = ventes["valeur_fonciere"] / ventes["surface_reelle_bati"]
    par_commune = prix_m2.groupby(ventes["code_commune"]).agg(["median", "size"])
    par_commune = par_commune[par_commune["size"] >= MIN_VENTES_COMMUNE]["median"]
    return {
        "commune": par_commune.to_dict(),
        "departement": prix_m2.groupby(ventes["code_departement"]).median().to_dict(),
        "global": float(prix_m2.median()),
    }


def ajouter_prix_m2_commune(df: pd.DataFrame, references: dict) -> pd.DataFrame:
    df = df.copy()
    valeur = df["code_commune"].map(references["commune"])
    valeur = valeur.fillna(df["code_departement"].map(references["departement"]))
    df["prix_m2_commune"] = valeur.fillna(references["global"]).astype(float)
    return df


def tranche_surface(surface: float) -> int:
    return int(min(surface, 200) // 10 * 10)


@lru_cache(maxsize=1)
def charger_modele() -> dict:
    if not FICHIER_MODELE.exists():
        raise FileNotFoundError(
            f"Modèle introuvable ({FICHIER_MODELE}). Lancer d'abord "
            "scripts/preparer_donnees.py puis scripts/entrainer_modele.py.")
    return joblib.load(FICHIER_MODELE)


def normaliser_nom(nom: str) -> str:
    nom = unicodedata.normalize("NFKD", str(nom)).encode("ascii", "ignore").decode()
    nom = re.sub(r"[-'’_.,]", " ", nom.lower())
    nom = re.sub(r"\s+", " ", nom).strip()
    nom = re.sub(r"^(st|ste)\b", lambda m: "saint" if m.group(1) == "st" else "sainte", nom)
    return nom


@lru_cache(maxsize=1)
def _table_communes() -> pd.DataFrame:
    if not FICHIER_COMMUNES.exists():
        raise FileNotFoundError(f"{FICHIER_COMMUNES} introuvable (lancer scripts/preparer_donnees.py)")
    communes = pd.read_csv(FICHIER_COMMUNES, dtype={"code_commune": str, "code_postal": str,
                                                    "codes_postaux": str, "code_departement": str})
    communes["nom_normalise"] = communes["nom_commune"].map(normaliser_nom)
    communes["codes_postaux"] = communes["codes_postaux"].fillna("")
    return communes


def communes_connues() -> list[str]:
    return sorted(_table_communes()["nom_commune"].unique().tolist())


def trouver_commune(commune: str | None, code_postal: str | None = None) -> pd.Series:
    table = _table_communes()
    code_postal = str(code_postal).strip() if code_postal else None

    if not commune:
        if not code_postal:
            raise ValueError("Commune et code postal absents : impossible de localiser le bien.")
        candidats = table[table["codes_postaux"].str.split("|").map(lambda l: code_postal in l)]
        if len(candidats) != 1:
            raise ValueError(f"Commune absente et code postal {code_postal} ambigu ou inconnu "
                             f"({len(candidats)} communes possibles) : préciser la commune.")
        return candidats.iloc[0]

    candidats = table[table["nom_normalise"] == normaliser_nom(commune)]
    if candidats.empty:
        raise ValueError(f"Commune inconnue : « {commune} ». Le modèle ne couvre que les communes "
                         "du Territoire de Belfort (90), du Doubs (25) et de la Haute-Saône (70) "
                         "ayant au moins une vente DVF 2021-2024.")
    if len(candidats) > 1 and code_postal:
        avec_cp = candidats[candidats["codes_postaux"].str.split("|").map(lambda l: code_postal in l)]
        if not avec_cp.empty:
            candidats = avec_cp
    return candidats.sort_values("nb_ventes", ascending=False).iloc[0]


def _champ(annonce, nom):
    if isinstance(annonce, dict):
        return annonce.get(nom)
    return getattr(annonce, nom, None)


def _est_vide(valeur) -> bool:
    return valeur is None or (isinstance(valeur, float) and math.isnan(valeur))


def preparer_entree(annonce) -> pd.DataFrame:
    artefact = charger_modele()

    type_bien = _champ(annonce, "type_bien")
    if type_bien not in ("Appartement", "Maison"):
        raise ValueError(f"type_bien doit valoir 'Appartement' ou 'Maison' (reçu : {type_bien!r}).")

    surface = _champ(annonce, "surface_m2")
    if _est_vide(surface) or float(surface) <= 0:
        raise ValueError("Surface habitable manquante : impossible d'estimer le prix.")
    surface = float(surface)

    commune = trouver_commune(_champ(annonce, "commune"), _champ(annonce, "code_postal"))

    nb_pieces = _champ(annonce, "nb_pieces")
    if _est_vide(nb_pieces):
        table = artefact["pieces_par_surface"]
        nb_pieces = table.get(f"{type_bien}|{tranche_surface(surface)}",
                              max(1, round(surface / 20)))

    terrain = _champ(annonce, "surface_terrain_m2")
    if _est_vide(terrain):
        if type_bien == "Maison" and _champ(annonce, "exterieur") == "jardin":
            terrain = artefact["terrain_median_maison"]
        else:
            terrain = 0.0

    ligne = pd.DataFrame([{
        "type_local": type_bien,
        "surface_reelle_bati": surface,
        "nombre_pieces_principales": float(nb_pieces),
        "surface_terrain": float(terrain),
        "latitude": float(commune["latitude"]),
        "longitude": float(commune["longitude"]),
        "code_departement": str(commune["code_departement"]),
        "code_commune": str(commune["code_commune"]),
    }])
    ligne = ajouter_prix_m2_commune(ligne, artefact["references_prix_m2"])
    return ligne[FEATURES]


def predire_prix(annonce) -> float:
    artefact = charger_modele()
    entree = preparer_entree(annonce)
    prediction = float(artefact["pipeline"].predict(entree)[0])
    if artefact["cible_log"]:
        prediction = math.exp(prediction)
    return round(prediction, -2)


def bornes_verdict() -> tuple[float, float]:
    try:
        bas, haut = charger_modele()["intervalle_80"]
        return float(bas), float(haut)
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return 1 - SEUIL_VERDICT, 1 + SEUIL_VERDICT


def verdict(prix_annonce: float, prix_estime: float) -> str:
    if prix_annonce is None or prix_estime is None or prix_estime <= 0:
        raise ValueError("Prix de l'annonce ou estimation manquant : verdict impossible.")
    bas, haut = bornes_verdict()
    ratio = prix_annonce / prix_estime
    if ratio > haut:
        return "sur-évaluée"
    if ratio < bas:
        return "sous-évaluée"
    return "dans la norme"
