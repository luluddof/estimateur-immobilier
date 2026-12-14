import os
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from dotenv import load_dotenv
from pydantic import ValidationError

load_dotenv()

MODELE_DECISION = os.getenv("DECISION_MODEL") or "typesafe/jev-1.14"
MODELE_EXTRACTION = os.getenv("EXTRACTION_MODEL") or "cloudflare/clairic"
IDENTIFIANT = "system-one/jev-clairic"
SEUIL_NULL = 0.5

CHAMPS_CHOIX = {
    "type_bien": {
        "Appartement": "appartement, studio, duplex, loft, triplex",
        "Maison": "maison, villa, pavillon, longère, ferme, maison de ville ou mitoyenne",
    },
    "exterieur": {
        "jardin": "le bien a un jardin privatif",
        "terrasse": "le bien a une terrasse, mais pas de jardin",
        "balcon": "le bien a un balcon ou une loggia, mais ni terrasse ni jardin",
        "aucun": "aucun espace extérieur privatif n'est cité",
    },
}
CHAMPS_EXTRAITS = {
    "surface_m2": "number",
    "nb_pieces": "number",
    "commune": "text",
    "code_postal": "text",
    "surface_terrain_m2": "number",
    "prix_annonce": "number",
}


class DecisionErreur(Exception):
    pass


def url_alpha() -> str:
    base = (os.getenv("LLM_BASE_URL") or "").rstrip("/")
    if "openrouter.ai" not in base:
        raise DecisionErreur("Les modèles décisionnels passent par OpenRouter : LLM_BASE_URL doit pointer vers openrouter.ai.")
    return base.rsplit("/", 1)[0] + "/alpha"


def poster(route: str, corps: dict) -> dict:
    cle = os.getenv("LLM_API_KEY")
    if not cle:
        raise DecisionErreur("Variable LLM_API_KEY absente du .env.")
    for essai in range(4):
        try:
            reponse = requests.post(
                f"{url_alpha()}/{route}",
                headers={"Authorization": f"Bearer {cle}", "Content-Type": "application/json"},
                json=corps,
                timeout=20,
            )
        except requests.Timeout:
            if essai < 3:
                continue
            raise DecisionErreur(f"{route} : pas de réponse après 4 essais de 20 s.")
        if reponse.status_code == 429 and essai < 3:
            time.sleep(2 ** (essai + 1))
            continue
        if reponse.status_code != 200:
            raise DecisionErreur(f"{route} : erreur {reponse.status_code} : {reponse.text[:300]}")
        return reponse.json()
    raise DecisionErreur(f"{route} : trop de requêtes (429).")


def description(champ: str) -> str:
    from src.extraction import Annonce
    return Annonce.model_fields[champ].description


def decider(texte: str) -> dict:
    questions = {
        champ: {"type": "choice", "instructions": description(champ), "criteria": options}
        for champ, options in CHAMPS_CHOIX.items()
    }
    return poster("decisions", {"model": MODELE_DECISION, "state": texte, "questions": questions})


def extraire_champs(texte: str) -> dict:
    champs = {
        champ: {"type": type_champ, "instructions": description(champ)}
        for champ, type_champ in CHAMPS_EXTRAITS.items()
    }
    return poster("extractions", {"model": MODELE_EXTRACTION, "state": texte, "fields": champs})


def valeur_extraite(reponse: dict, champ: str):
    reponse_champ = reponse.get("answers", {}).get(champ) or {}
    if reponse_champ.get("value") is None or reponse_champ.get("p_null", 0) >= SEUIL_NULL:
        return None
    valeur = reponse_champ["value"]
    if champ == "nb_pieces":
        return int(round(float(valeur)))
    if champ == "code_postal":
        return str(valeur).strip()
    return valeur


def extraire_avec_infos(texte: str) -> tuple:
    from src.extraction import Annonce, ExtractionErreur

    debut = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futur_decision = pool.submit(decider, texte)
            futur_extraction = pool.submit(extraire_champs, texte)
            decision, extraction = futur_decision.result(), futur_extraction.result()
    except (DecisionErreur, requests.RequestException) as e:
        raise ExtractionErreur(str(e)) from e
    duree = time.perf_counter() - debut

    reponses_choix = decision.get("answers", {})
    champs = {
        champ: (reponses_choix.get(champ) or {}).get("choice")
        for champ in CHAMPS_CHOIX
    }
    champs.update({champ: valeur_extraite(extraction, champ) for champ in CHAMPS_EXTRAITS})
    try:
        annonce = Annonce(**champs)
    except ValidationError as e:
        raise ExtractionErreur(f"Réponse des modèles décisionnels inexploitable : {e}") from e

    usage_d, usage_e = decision.get("usage", {}), extraction.get("usage", {})
    confiances = {
        champ: round(float(r["confidence"]), 3)
        for source in (reponses_choix, extraction.get("answers", {}))
        for champ, r in source.items()
        if isinstance(r, dict) and r.get("confidence") is not None
    }
    infos = {
        "modele": f"{decision.get('model', MODELE_DECISION)} + {extraction.get('model', MODELE_EXTRACTION)}",
        "tokens_entree": (usage_d.get("input_tokens") or 0) + (usage_e.get("input_tokens") or 0),
        "tokens_sortie": (usage_d.get("output_tokens") or 0) + (usage_e.get("output_tokens") or 0),
        "cout_usd": round((usage_d.get("cost") or 0) + (usage_e.get("cost") or 0), 7),
        "confiances": confiances,
        "duree_s": round(duree, 2),
    }
    return annonce, infos
