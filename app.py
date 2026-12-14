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

AUTRE_MODELE = "__autre__"
MODELES_LLM = {
    "": f"Modèle du .env ({os.getenv('LLM_MODEL', 'non défini')})",
    "system-one/jev-clairic": "Jev 1.14 + Clairic · modèles décisionnels, sans LLM · entrée 0,04 $ + 0,10 $, sortie gratuite",
    "anthropic/claude-haiku-5.5": "Claude Haiku 5.5 · Anthropic · 0,10 $ / 0,50 $",
    "openai/gpt-6-luna": "GPT-6 Luna · OpenAI · 0,10 $ / 0,50 $",
    "mistralai/mistral-small-2603": "Mistral Small (2026) · 0,15 $ / 0,60 $",
    "google/gemini-3.5-flash-lite": "Gemini 3.5 Flash Lite · Google · 0,30 $ / 2,50 $",
    "mistralai/mistral-small-3.2-24b-instruct": "Mistral Small 3.2 · modèle des expériences · 0,07 $ / 0,20 $",
    "meta-llama/llama-3.1-8b-instruct": "Llama 3.1 8B · petit modèle de comparaison · 0,05 $ / 0,08 $",
    AUTRE_MODELE: "Autre modèle (saisir l'identifiant)…",
}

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
    bas, haut = mod_modele.bornes_verdict()
    mini = f"{bas * prix_estime:,.0f}".replace(",", " ")
    maxi = f"{haut * prix_estime:,.0f}".replace(",", " ")
    st.caption(
        f"Fourchette « dans la norme » : de {mini} € à {maxi} € "
        f"(×{bas:.2f} à ×{haut:.2f} l'estimation). Sur les ventes 2024 du jeu de test, 80 % des prix "
        "réels tombent dans cette fourchette autour de l'estimation du modèle. "
        "La régression est entraînée sur des prix de **vente** (DVF), pas sur des prix d'annonce, "
        "et ignore l'état du bien, le DPE, l'étage… Le verdict est indicatif."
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
    choix_modele = c2.selectbox(
        "Modèle LLM",
        list(MODELES_LLM),
        format_func=lambda m: MODELES_LLM[m],
        help="Modèles OpenRouter récents avec un bon rapport coût / qualité. Prix en dollars par million de tokens (entrée / sortie).",
    )
    if choix_modele == AUTRE_MODELE:
        modele_llm = c2.text_input("Identifiant OpenRouter", value="", placeholder="fournisseur/modele") or None
    else:
        modele_llm = choix_modele or None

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
        infos = dict(res["infos"] or {})
        confiances = infos.pop("confiances", None)
        if infos:
            st.markdown("**Coût de l'appel**")
            st.dataframe(pd.DataFrame([infos]).T.rename(columns={0: "valeur"}).astype(str), width="stretch")
        if confiances:
            st.markdown("**Confiance des modèles décisionnels par champ**")
            st.dataframe(pd.Series(confiances, name="confiance").to_frame(), width="stretch")
        if res.get("attendu"):
            st.markdown("**Valeurs attendues (annotation)**")
            comparaison = pd.DataFrame(
                {"extrait": pd.Series(res["champs"]), "attendu": pd.Series(res["attendu"])}
            )
            comparaison["ok"] = [
                "✔" if egal(a, b) else "✘" for a, b in zip(comparaison["extrait"], comparaison["attendu"])
            ]
            st.dataframe(comparaison.astype(str), width="stretch")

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
        "Le modèle est entraîné sur les ventes DVF des départements 90, 25 et 70 "
        "(appartements et maisons). Découpage temporel : apprentissage sur 2021-2023, "
        "test sur les ventes 2024, jamais vues pendant l'entraînement."
    )
    if not FICHIER_RESULTATS_REG.exists():
        st.info("Aucun résultat trouvé. Lancez `python scripts/entrainer_modele.py`.")
        return
    try:
        resultats = json.loads(FICHIER_RESULTATS_REG.read_text(encoding="utf-8"))
    except Exception as e:
        st.error(f"Lecture impossible de `{FICHIER_RESULTATS_REG.name}` : {e}")
        return

    st.subheader("Expérience 1 : trois modèles sur le test 2024")
    st.caption(f"{resultats.get('nb_lignes_train', '?')} ventes d'apprentissage, "
               f"{resultats.get('nb_lignes_test', '?')} ventes de test. Cible : {resultats.get('cible', '?')}.")
    metriques = resultats.get("metriques_test", {})
    if metriques:
        st.dataframe(pd.DataFrame(metriques).T, width="stretch")
    st.write(f"Modèle retenu : **{resultats.get('modele_retenu', '?')}** ({resultats.get('critere_choix', '')}).")

    par_type = resultats.get("metriques_test_par_type")
    if par_type:
        st.markdown("**Modèle retenu, par type de bien**")
        st.dataframe(pd.DataFrame(par_type).T, width="stretch")

    experience = resultats.get("experience_profondeur_xgboost")
    if experience:
        st.subheader("Expérience 2 : profondeur des arbres XGBoost")
        st.caption(f"Protocole : {experience.get('protocole', '')}. Le test 2024 n'est pas utilisé pour ce choix.")
        df = pd.DataFrame(experience["resultats"]).T
        df.index.name = "max_depth"
        st.dataframe(df, width="stretch")
        st.line_chart(df)
        st.write(f"Profondeur retenue : **{experience.get('profondeur_retenue')}**. Quand la profondeur augmente, "
                 "l'erreur d'apprentissage chute alors que l'erreur de validation stagne : c'est le surapprentissage.")

    intervalle = resultats.get("intervalle_80_ratio_reel_sur_estime")
    if intervalle:
        st.subheader("Seuil du verdict")
        st.write(f"Sur le test 2024, 80 % des ventes ont un prix réel compris entre **×{intervalle[0]:.2f}** et "
                 f"**×{intervalle[1]:.2f}** le prix estimé. Une annonce n'est dite sur- ou sous-évaluée "
                 "que si son prix sort de cette fourchette : en dessous, l'écart peut venir de l'erreur du modèle.")

    st.markdown("**Lecture des métriques**")
    for nom, explication in EXPLICATIONS_METRIQUES.items():
        st.markdown(f"- **{nom}** : {explication}")

    with st.expander("Fichier brut"):
        st.json(resultats)


def onglet_evaluation() -> None:
    st.header("Évaluation de l'extraction")
    st.write(
        "Comparaison des champs extraits par le LLM aux valeurs annotées à la main "
        "(`data/annonces.jsonl`, 30 annonces), sans exemples (zero-shot) et avec 3 exemples (few-shot). "
        "Un nombre est compté juste à ±5 % près ; une commune après normalisation (accents, casse, tirets)."
    )
    fichiers = sorted(DOSSIER_RESULTATS.glob("extraction_*.json")) if DOSSIER_RESULTATS.exists() else []
    if not fichiers:
        st.info("Aucun résultat trouvé. Lancez `python scripts/evaluer_extraction.py`.")
        return

    rapports = {}
    for f in fichiers:
        try:
            rapports[f.stem.replace("extraction_", "")] = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            st.warning(f"`{f.name}` illisible : {e}")

    synthese, champs, difficultes = {}, {}, {}
    for nom, r in rapports.items():
        g = r.get("metriques", {}).get("global", {})
        synthese[nom] = {
            "JSON valides": g.get("taux_json_valide"),
            "annonces 100 % justes": g.get("annonce_entierement_correcte"),
            "moyenne des champs": g.get("moyenne_champs"),
            "tokens entrée": g.get("tokens_entree_moyen"),
            "tokens sortie": g.get("tokens_sortie_moyen"),
            "durée (s)": g.get("duree_moyenne_s"),
        }
        champs[nom] = {c: v.get("exactitude") for c, v in g.get("par_champ", {}).items()}
        difficultes[nom] = {d: v.get("annonce_entierement_correcte")
                            for d, v in r.get("metriques", {}).get("par_difficulte", {}).items()}

    st.subheader("Synthèse")
    st.dataframe(pd.DataFrame(synthese).T, width="stretch")
    st.subheader("Exactitude par champ")
    st.dataframe(pd.DataFrame(champs), width="stretch")
    st.subheader("Annonces entièrement justes, par difficulté")
    st.dataframe(pd.DataFrame(difficultes), width="stretch")

    chaine = DOSSIER_RESULTATS / "chaine_complete.json"
    if chaine.exists():
        st.subheader("Impact sur le prix estimé")
        contenu = json.loads(chaine.read_text(encoding="utf-8"))
        st.json(contenu.get("synthese", {}))
        st.dataframe(pd.DataFrame(contenu.get("annonces", [])), width="stretch")

    for nom, r in rapports.items():
        with st.expander(f"Erreurs détaillées : {nom}"):
            erreurs = r.get("erreurs", [])
            if not erreurs:
                st.write("Aucune erreur.")
            for e in erreurs:
                st.markdown(f"**Annonce {e.get('id')}** ({e.get('difficulte')}) : {e.get('texte')}")
                if e.get("note"):
                    st.caption(f"Piège : {e['note']}")
                if e.get("echec"):
                    st.error(f"{e['echec'].get('type')} : {e['echec'].get('message', '')[:300]}")
                else:
                    st.dataframe(pd.DataFrame(e.get("champs_faux", {})).T.astype(str), width="stretch")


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
