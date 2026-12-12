import os
import time

import openai
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

URL_PAR_DEFAUT = "https://api.mistral.ai/v1"
MODELE = os.getenv("LLM_MODEL") or "ministral-8b-latest"

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        cle = os.getenv("LLM_API_KEY")
        if not cle:
            raise RuntimeError(
                "Variable LLM_API_KEY absente. Copiez .env.example en .env "
                "et renseignez LLM_BASE_URL, LLM_API_KEY et LLM_MODEL."
            )
        _client = OpenAI(
            base_url=os.getenv("LLM_BASE_URL") or URL_PAR_DEFAUT,
            api_key=cle,
            timeout=60,
            max_retries=1,
        )
    return _client


def appeler(messages, modele=None, response_format=None, max_essais=5, **parametres):
    client = get_client()
    modele = modele or MODELE

    for essai in range(max_essais):
        try:
            if response_format is not None:
                return client.chat.completions.parse(
                    model=modele,
                    messages=messages,
                    response_format=response_format,
                    **parametres,
                )
            return client.chat.completions.create(
                model=modele, messages=messages, **parametres
            )
        except openai.RateLimitError:
            if essai == max_essais - 1:
                raise
            attente = 2 ** (essai + 1)
            print(f"Limite de requêtes atteinte (429), nouvel essai dans {attente} s...")
            time.sleep(attente)
