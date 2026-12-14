import json
import time
from typing import Literal, Optional

import openai
from pydantic import BaseModel, Field, ValidationError

from src import decision
from src.llm import MODELE, appeler


class Annonce(BaseModel):
    type_bien: Literal["Appartement", "Maison"] = Field(
        description=(
            "Type de bien. 'Maison' inclut villa, pavillon, longère, ferme, "
            "maison de ville, maison mitoyenne. 'Appartement' inclut studio, "
            "duplex, loft, triplex."
        )
    )
    surface_m2: Optional[float] = Field(
        description=(
            "Surface habitable en m² (nombre seul, ex. 72.5). Ne pas confondre "
            "avec la surface du terrain. null si non mentionnée, ne pas inventer."
        )
    )
    nb_pieces: Optional[int] = Field(
        description=(
            "Nombre de pièces principales (séjour + chambres, hors cuisine et "
            "salle de bain). T3 = 3 pièces, F4 = 4 pièces, studio = 1 pièce. "
            "Si seules les chambres sont données, nb_pieces = chambres + 1 "
            "(séjour). null si impossible à déterminer, ne pas inventer."
        )
    )
    commune: Optional[str] = Field(
        description=(
            "Nom de la commune où se trouve le bien, orthographe officielle "
            "avec majuscule et accents (ex. 'Belfort', 'Besançon', "
            "'Montbéliard'). Pas le nom du quartier. null si non mentionnée."
        )
    )
    code_postal: Optional[str] = Field(
        description=(
            "Code postal à 5 chiffres sous forme de texte (ex. '90000'), "
            "uniquement s'il est écrit dans l'annonce. null sinon, ne pas le "
            "deviner à partir de la commune."
        )
    )
    exterieur: Literal["aucun", "balcon", "terrasse", "jardin"] = Field(
        description=(
            "Principal espace extérieur privatif. S'il y en a plusieurs, garder "
            "le plus grand selon l'ordre jardin > terrasse > balcon. Une loggia "
            "compte comme 'balcon'. 'aucun' si rien n'est mentionné."
        )
    )
    surface_terrain_m2: Optional[float] = Field(
        description=(
            "Surface du terrain en m² (convertir : 1 are = 100 m², "
            "1 hectare = 10 000 m²). null si non indiquée ou pour un "
            "appartement sans terrain."
        )
    )
    prix_annonce: Optional[float] = Field(
        description=(
            "Prix de vente affiché en euros, nombre seul (ex. '185 000 €' -> "
            "185000, '210 k€' -> 210000). Prendre le prix frais d'agence "
            "inclus s'il est donné. null si absent."
        )
    )


PROMPT_SYSTEME = """Tu es un assistant qui extrait des informations d'annonces immobilières de vente rédigées en français.
Lis l'annonce et remplis tous les champs du schéma JSON demandé.
Règles :
- Ne recopie que ce qui est écrit dans l'annonce : si une information n'est pas mentionnée, mets null (ou "aucun" pour l'extérieur). N'invente jamais une valeur.
- Les nombres sont des nombres sans unité (m², €) ni espace.
- La surface habitable et la surface du terrain sont deux champs différents.
- T3 / F3 = 3 pièces ; studio = 1 pièce.
- Réponds uniquement avec le JSON."""


EXEMPLES = [
    (
        "À vendre à Valdoie (90300), dans une petite copropriété calme, bel "
        "appartement F3 de 68 m² au 2e étage avec balcon exposé sud. Cuisine "
        "équipée, deux chambres, cave et place de parking. Prix : 112 000 € FAI.",
        Annonce(
            type_bien="Appartement",
            surface_m2=68,
            nb_pieces=3,
            commune="Valdoie",
            code_postal="90300",
            exterieur="balcon",
            surface_terrain_m2=None,
            prix_annonce=112000,
        ),
    ),
    (
        "Exclusivité ! Pavillon de plain-pied sur la commune d'Audincourt, "
        "proche écoles. 4 chambres, séjour lumineux, garage double, le tout "
        "sur un terrain clos et arboré de 6 ares. Surface habitable 115 m². "
        "Terrasse et jardin. 229 500 euros.",
        Annonce(
            type_bien="Maison",
            surface_m2=115,
            nb_pieces=5,
            commune="Audincourt",
            code_postal=None,
            exterieur="jardin",
            surface_terrain_m2=600,
            prix_annonce=229500,
        ),
    ),
    (
        "Besançon, quartier Battant : studio rénové idéal investisseur ou "
        "étudiant, kitchenette, salle d'eau, proche tram. Contactez-nous "
        "pour le prix.",
        Annonce(
            type_bien="Appartement",
            surface_m2=None,
            nb_pieces=1,
            commune="Besançon",
            code_postal=None,
            exterieur="aucun",
            surface_terrain_m2=None,
            prix_annonce=None,
        ),
    ),
]


def construire_messages(texte: str, few_shot: bool = False) -> list[dict]:
    messages = [{"role": "system", "content": PROMPT_SYSTEME}]
    if few_shot:
        for annonce_ex, attendu in EXEMPLES:
            messages.append({"role": "user", "content": annonce_ex})
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(attendu.model_dump(), ensure_ascii=False),
                }
            )
    messages.append({"role": "user", "content": texte})
    return messages


class ExtractionErreur(Exception):
    pass


def extraire_avec_infos(
    texte: str, few_shot: bool = False, modele: str | None = None
) -> tuple[Annonce, dict]:
    modele = modele or MODELE
    if modele == decision.IDENTIFIANT:
        return decision.extraire_avec_infos(texte)
    debut = time.perf_counter()
    try:
        reponse = appeler(
            construire_messages(texte, few_shot),
            modele=modele,
            response_format=Annonce,
            temperature=0,
            max_tokens=600,
        )
    except (ValidationError, openai.LengthFinishReasonError) as e:
        raise ExtractionErreur(f"Réponse du LLM inexploitable : {e}") from e
    duree = time.perf_counter() - debut

    message = reponse.choices[0].message
    annonce = message.parsed
    if annonce is None:
        raison = getattr(message, "refusal", None) or message.content
        raise ExtractionErreur(f"Le LLM n'a pas renvoyé d'annonce valide : {raison!r}")

    usage = reponse.usage
    infos = {
        "modele": modele,
        "tokens_entree": usage.prompt_tokens if usage else None,
        "tokens_sortie": usage.completion_tokens if usage else None,
        "duree_s": round(duree, 2),
    }
    return annonce, infos


def extraire(texte: str, few_shot: bool = False, modele: str | None = None) -> Annonce:
    annonce, _ = extraire_avec_infos(texte, few_shot=few_shot, modele=modele)
    return annonce
