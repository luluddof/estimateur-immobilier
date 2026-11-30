from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st

RACINE = Path(__file__).resolve().parent
FICHIER_ANNONCES = RACINE / "data" / "annonces.jsonl"
FICHIER_RESULTATS_REG = RACINE / "models" / "resultats_regression.json"
DOSSIER_RESULTATS = RACINE / "resultats"

TYPES_BIEN = ["Appartement", "Maison"]
EXTERIEURS = ["aucun", "balcon", "terrasse", "jardin"]

st.set_page_config(page_title="Estimateur d'annonces immobilières", layout="wide")

try:
    from dotenv import load_dotenv

    load_dotenv(RACINE / ".env")
except ImportError:
    pass

ERREUR_EXTRACTION = None
try:
    from src import extraction as mod_extraction
except Exception as e:
    mod_extraction = None
    ERREUR_EXTRACTION = f"{type(e).__name__} : {e}"

ERREUR_MODELE = None
try:
    from src import modele as mod_modele
except Exception as e:
    mod_modele = None
    ERREUR_MODELE = f"{type(e).__name__} : {e}"


@st.cache_resource(show_spinner="Chargement du modèle de régression…")
def charger_modele_cache():
    return mod_modele.charger_modele()


@st.cache_data
def communes_connues_cache() -> list[str]:
    try:
        return sorted(mod_modele.communes_connues())
    except Exception:
        return []


@st.cache_data
def charger_annonces_exemple() -> list[dict]:
    if not FICHIER_ANNONCES.exists():
        return []
    annonces = []
    with open(FICHIER_ANNONCES, encoding="utf-8") as f:
        for ligne in f:
            ligne = ligne.strip()
            if ligne:
                try:
                    annonces.append(json.loads(ligne))
                except json.JSONDecodeError:
                    continue
    return annonces


def cle_api_presente() -> bool:
    return bool(os.getenv("LLM_API_KEY"))


def vers_dict(annonce) -> dict:
    if annonce is None:
        return {}
    if hasattr(annonce, "model_dump"):
        return annonce.model_dump()
    return dict(annonce)


def appeler_extraction(texte: str, few_shot: bool, modele_llm: str | None):
    if hasattr(mod_extraction, "extraire_avec_infos"):
        annonce, infos = mod_extraction.extraire_avec_infos(texte, few_shot, modele_llm)
        return annonce, dict(infos or {})
    debut = time.perf_counter()
    annonce = mod_extraction.extraire(texte, few_shot=few_shot, modele=modele_llm)
    return annonce, {"duree_s": round(time.perf_counter() - debut, 2)}


def egal(a, b) -> bool:
    if a is None or b is None or (isinstance(a, float) and pd.isna(a)) or (isinstance(b, float) and pd.isna(b)):
        return (a is None or pd.isna(a)) and (b is None or pd.isna(b))
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()


def message_erreur_llm(e: Exception) -> str:
    texte = str(e)
    bas = texte.lower()
    if not cle_api_presente() or "api_key" in bas or "api key" in bas or "401" in bas or "unauthorized" in bas:
        return (
            "Problème de clé API : copiez `.env.example` en `.env` et renseignez "
            "`LLM_BASE_URL`, `LLM_API_KEY` et `LLM_MODEL` (par ex. Mistral : "
            "`https://api.mistral.ai/v1`, `ministral-8b-latest`), puis relancez l'appli. "
            "En attendant, utilisez le mode « Saisie manuelle ».\n\n"
            f"Détail : {texte}"
        )
    if "429" in bas or "rate" in bas:
        return f"Limite de requêtes atteinte chez le fournisseur LLM, réessayez dans un instant.\n\nDétail : {texte}"
    if "validation" in bas:
        return f"La réponse du LLM ne respecte pas le schéma Pydantic.\n\nDétail : {texte}"
    return f"Erreur lors de l'appel au LLM : {texte}"


def formulaire_champs(valeurs: dict, cle: str) -> dict | None:
    communes = communes_connues_cache()
    with st.form(f"form_{cle}"):
        c1, c2, c3 = st.columns(3)
        with c1:
            type_bien = st.selectbox(
                "Type de bien", TYPES_BIEN,
                index=TYPES_BIEN.index(valeurs.get("type_bien")) if valeurs.get("type_bien") in TYPES_BIEN else 0,
            )
            surface = st.number_input(
                "Surface habitable (m²)", min_value=0.0, step=1.0,
                value=float(valeurs.get("surface_m2") or 0.0),
                help="0 = non renseignée",
            )
            nb_pieces = st.number_input(
                "Nombre de pièces", min_value=0, step=1,
                value=int(valeurs.get("nb_pieces") or 0),
                help="0 = non renseigné",
            )
        with c2:
            commune_init = valeurs.get("commune") or ""
            if communes:
                options = [""] + communes
                if commune_init and commune_init not in options:
                    options.insert(1, commune_init)
                commune = st.selectbox("Commune", options, index=options.index(commune_init) if commune_init in options else 0)
            else:
                commune = st.text_input("Commune", value=commune_init)
            code_postal = st.text_input("Code postal", value=valeurs.get("code_postal") or "")
            exterieur = st.selectbox(
                "Extérieur", EXTERIEURS,
                index=EXTERIEURS.index(valeurs.get("exterieur")) if valeurs.get("exterieur") in EXTERIEURS else 0,
            )
        with c3:
            terrain = st.number_input(
                "Surface du terrain (m²)", min_value=0.0, step=10.0,
                value=float(valeurs.get("surface_terrain_m2") or 0.0),
                help="0 = non renseignée",
            )
            prix = st.number_input(
                "Prix affiché (€)", min_value=0.0, step=1000.0,
                value=float(valeurs.get("prix_annonce") or 0.0),
                help="0 = non renseigné (pas de verdict possible)",
            )
        valide = st.form_submit_button("Estimer le prix avec la régression", type="primary")
    if not valide:
        return None
    return {
        "type_bien": type_bien,
        "surface_m2": surface or None,
        "nb_pieces": int(nb_pieces) or None,
        "commune": (commune or "").strip() or None,
        "code_postal": code_postal.strip() or None,
        "exterieur": exterieur,
        "surface_terrain_m2": terrain or None,
        "prix_annonce": prix or None,
    }


def afficher_estimation(champs: dict) -> None:
    st.subheader("Étape 2 — Estimation par la régression")
    if mod_modele is None:
        st.error(f"Le module `src/modele.py` n'est pas disponible : {ERREUR_MODELE}")
        return
    if not champs.get("surface_m2"):
        st.error("Surface manquante : la régression a besoin de la surface habitable. Complétez-la dans le formulaire.")
        return
    if not champs.get("commune"):
        st.error("Commune manquante : indiquez la commune dans le formulaire.")
        return
    try:
        charger_modele_cache()
    except FileNotFoundError as e:
        st.error(
            "Modèle introuvable. Lancez d'abord `python scripts/preparer_donnees.py` puis "
            f"`python scripts/entrainer_modele.py`.\n\nDétail : {e}"
        )
        return
    except Exception as e:
        st.error(f"Impossible de charger le modèle : {e}")
        return

    entree = champs
    if mod_extraction is not None:
        try:
            entree = mod_extraction.Annonce(**champs)
        except Exception:
            entree = champs
    try:
        prix_estime = float(mod_modele.predire_prix(entree))
    except ValueError as e:
        message = str(e)
        if "commune" in message.lower():
            st.error(
                f"Commune inconnue du modèle : {message}\n\n"
                "Le modèle ne couvre que le Territoire de Belfort (90), le Doubs (25) et la Haute-Saône (70). "
                "Vérifiez l'orthographe ou choisissez une commune dans la liste."
            )
        else:
            st.error(f"Estimation impossible : {message}")
        return
    except Exception as e:
        st.error(f"Erreur pendant la prédiction : {type(e).__name__} : {e}")
        return

    prix_annonce = champs.get("prix_annonce")
    c1, c2, c3 = st.columns(3)
    c1.metric("Prix estimé (régression)", f"{prix_estime:,.0f} €".replace(",", " "))
    if champs.get("surface_m2"):
        c1.caption(f"soit {prix_estime / champs['surface_m2']:,.0f} €/m²".replace(",", " "))
    if not prix_annonce:
        c2.info("Pas de prix affiché : impossible de juger l'annonce.")
        return
    ecart = (prix_annonce - prix_estime) / prix_estime * 100
    c2.metric("Prix affiché", f"{prix_annonce:,.0f} €".replace(",", " "), f"{ecart:+.1f} % vs estimation", delta_color="inverse")

    try:
        v = mod_modele.verdict(prix_annonce, prix_estime)
    except Exception as e:
        st.error(f"Erreur dans `verdict` : {e}")
        return
    with c3:
        v_bas = v.lower()
        texte = f"Annonce **{v}** (écart {ecart:+.1f} %)"
        if v_bas.startswith("sur"):
            st.error(texte)
        elif v_bas.startswith("sous"):
            st.success(texte)
        else:
            st.info(texte)
    st.caption(
        "Attention : la régression est entraînée sur des prix de **vente** (DVF), pas sur des prix "
        "d'annonce, et ignore l'état du bien, le DPE, l'étage… Le verdict est indicatif."
    )


def onglet_estimer() -> None:
    st.header("Estimer une annonce")
    if mod_modele is None:
        st.warning(f"Module `src/modele.py` indisponible pour l'instant : {ERREUR_MODELE}")

    mode = st.radio(
        "Mode", ["Extraction par le LLM", "Saisie manuelle (sans LLM)"], horizontal=True,
        help="La saisie manuelle permet de tester la régression sans clé API.",
    )

    if mode.startswith("Saisie"):
        st.subheader("Saisie manuelle des caractéristiques")
        champs = formulaire_champs({}, "manuel")
        if champs:
            st.session_state["champs_manuel"] = champs
        if "champs_manuel" in st.session_state:
            afficher_estimation(st.session_state["champs_manuel"])
        return

    if mod_extraction is None:
        st.error(f"Le module `src/extraction.py` n'est pas disponible : {ERREUR_EXTRACTION}")
        return
    if not cle_api_presente():
        st.warning(
            "Aucune clé API trouvée (`LLM_API_KEY`). Copiez `.env.example` en `.env`, renseignez la clé, "
            "puis relancez l'appli. Vous pouvez utiliser le mode « Saisie manuelle » en attendant."
        )

    exemples = charger_annonces_exemple()
    texte_defaut = ""
    attendu = None
    if exemples:
        libelles = ["(texte libre)"] + [f"#{a.get('id')} — {str(a.get('texte', ''))[:70]}…" for a in exemples]
        choix = st.selectbox("Annonce d'exemple (data/annonces.jsonl)", range(len(libelles)), format_func=lambda i: libelles[i])
        if choix > 0:
            texte_defaut = exemples[choix - 1].get("texte", "")
            attendu = exemples[choix - 1].get("attendu")
    else:
        choix = 0

    texte = st.text_area("Texte de l'annonce", value=texte_defaut, height=180, key=f"texte_{choix}")
    c1, c2 = st.columns([1, 3])
    few_shot = c1.checkbox("Few-shot", value=False, help="Ajoute des exemples annotés dans le prompt.")
    modele_llm = c2.text_input("Modèle LLM (vide = LLM_MODEL du .env)", value="") or None

    if st.button("Extraire avec le LLM", type="primary", disabled=not texte.strip()):
        with st.spinner("Appel au LLM…"):
            try:
                annonce, infos = appeler_extraction(texte, few_shot, modele_llm)
                st.session_state["extraction"] = {"champs": vers_dict(annonce), "infos": infos, "attendu": attendu}
                st.session_state.pop("champs_llm", None)
            except Exception as e:
                st.session_state.pop("extraction", None)
                st.error(message_erreur_llm(e))

    res = st.session_state.get("extraction")
    if not res:
        return

    st.subheader("Étape 1 — Sortie structurée du LLM")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**JSON extrait (conforme au schéma `Annonce`)**")
        st.json(res["champs"])
    with c2:
        infos = res["infos"]
        if infos:
            st.markdown("**Coût de l'appel**")
            st.dataframe(pd.DataFrame([infos]).T.rename(columns={0: "valeur"}).astype(str), use_container_width=True)
        if res.get("attendu"):
            st.markdown("**Valeurs attendues (annotation)**")
            comparaison = pd.DataFrame(
                {"extrait": pd.Series(res["champs"]), "attendu": pd.Series(res["attendu"])}
            )
            comparaison["ok"] = [
                "✔" if egal(a, b) else "✘" for a, b in zip(comparaison["extrait"], comparaison["attendu"])
            ]
            st.dataframe(comparaison.astype(str), use_container_width=True)

    st.markdown("**Corriger les champs avant la régression** (facultatif)")
    champs = formulaire_champs(res["champs"], "llm")
    if champs:
        st.session_state["champs_llm"] = champs
    if "champs_llm" in st.session_state:
        afficher_estimation(st.session_state["champs_llm"])


EXPLICATIONS_METRIQUES = {
    "MAE": "erreur absolue moyenne, en euros : de combien le modèle se trompe en moyenne.",
    "RMSE": "racine de l'erreur quadratique moyenne, en euros : pénalise davantage les grosses erreurs.",
    "R²": "part de la variance des prix expliquée par le modèle (1 = parfait, 0 = pas mieux que la moyenne).",
    "MAPE": "erreur absolue moyenne en pourcentage du prix réel : comparable entre petits et grands biens.",
}


def onglet_modele() -> None:
    st.header("Le modèle de régression")
    st.write(
        "Le modèle est entraîné sur les ventes DVF 2021-2024 des départements 90, 25 et 70 "
        "(appartements et maisons). Plusieurs modèles sont comparés sur un jeu de test."
    )
    if not FICHIER_RESULTATS_REG.exists():
        st.info("Aucun résultat trouvé. Lancez `python scripts/entrainer_modele.py`.")
        return
    try:
        resultats = json.loads(FICHIER_RESULTATS_REG.read_text(encoding="utf-8"))
    except Exception as e:
        st.error(f"Lecture impossible de `{FICHIER_RESULTATS_REG.name}` : {e}")
        return

    tableau = tableau_metriques(resultats)
    if tableau is not None:
        st.dataframe(tableau, use_container_width=True)
    else:
        st.json(resultats)

    st.markdown("**Lecture des métriques**")
    for nom, explication in EXPLICATIONS_METRIQUES.items():
        st.markdown(f"- **{nom}** : {explication}")

    with st.expander("Fichier brut"):
        st.json(resultats)


def tableau_metriques(resultats) -> pd.DataFrame | None:
    candidats = resultats
    if isinstance(resultats, dict):
        for cle in ("modeles", "models", "resultats", "metriques", "metrics"):
            if cle in resultats:
                candidats = resultats[cle]
                break
    try:
        if isinstance(candidats, list) and candidats and all(isinstance(x, dict) for x in candidats):
            df = pd.DataFrame(candidats)
            for col in ("modele", "model", "nom", "name"):
                if col in df.columns:
                    df = df.set_index(col)
                    break
            return df
        if isinstance(candidats, dict) and candidats and all(isinstance(v, dict) for v in candidats.values()):
            df = pd.DataFrame(candidats).T
            df = df[[c for c in df.columns if df[c].map(lambda x: not isinstance(x, (dict, list))).all()]]
            return df if not df.empty else None
    except Exception:
        return None
    return None


def onglet_evaluation() -> None:
    st.header("Évaluation de l'extraction")
    st.write(
        "Comparaison des champs extraits par le LLM aux valeurs annotées à la main "
        "(`data/annonces.jsonl`), en zero-shot et en few-shot."
    )
    fichiers = sorted(DOSSIER_RESULTATS.glob("extraction_*.json")) if DOSSIER_RESULTATS.exists() else []
    if not fichiers:
        st.info("Aucun résultat trouvé. Lancez `python scripts/evaluer_extraction.py`.")
        return

    lignes = []
    contenus = {}
    for f in fichiers:
        try:
            contenu = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            st.warning(f"`{f.name}` illisible : {e}")
            continue
        contenus[f.name] = contenu
        if isinstance(contenu, dict):
            ligne = {"fichier": f.name}
            ligne.update({k: v for k, v in contenu.items() if isinstance(v, (int, float, str, bool)) or v is None})
            lignes.append(ligne)
    if lignes and any(len(l) > 1 for l in lignes):
        st.subheader("Synthèse")
        st.dataframe(pd.DataFrame(lignes).set_index("fichier"), use_container_width=True)

    for nom, contenu in contenus.items():
        with st.expander(nom, expanded=len(contenus) == 1):
            afficher_robuste(contenu)


def afficher_robuste(contenu) -> None:
    if isinstance(contenu, list) and contenu and all(isinstance(x, dict) for x in contenu):
        st.dataframe(pd.DataFrame(contenu).astype(str), use_container_width=True)
        return
    if not isinstance(contenu, dict):
        st.json(contenu)
        return
    reste = {}
    for cle, val in contenu.items():
        if isinstance(val, dict) and val and all(not isinstance(v, (dict, list)) for v in val.values()):
            st.markdown(f"**{cle}**")
            st.dataframe(pd.DataFrame([val]).T.rename(columns={0: "valeur"}).astype(str), use_container_width=True)
        elif isinstance(val, dict) and val and all(isinstance(v, dict) for v in val.values()):
            st.markdown(f"**{cle}**")
            st.dataframe(pd.DataFrame(val).T.astype(str), use_container_width=True)
        elif isinstance(val, list) and val and all(isinstance(x, dict) for x in val):
            st.markdown(f"**{cle}**")
            st.dataframe(pd.DataFrame(val).astype(str), use_container_width=True)
        else:
            reste[cle] = val
    if reste:
        st.json(reste)


st.title("Estimateur d'annonces immobilières")
st.caption(
    "Un LLM extrait les caractéristiques d'une annonce (sortie structurée), une régression "
    "entraînée sur les ventes DVF estime le prix, l'appli signale les annonces sur- ou sous-évaluées. "
    "Zone : Territoire de Belfort, Doubs, Haute-Saône."
)

t1, t2, t3 = st.tabs(["Estimer une annonce", "Le modèle de régression", "Évaluation de l'extraction"])
with t1:
    onglet_estimer()
with t2:
    onglet_modele()
with t3:
    onglet_evaluation()
