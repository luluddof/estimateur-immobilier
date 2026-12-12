import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))
from src.modele import (FEATURES, ajouter_prix_m2_commune,
                        calculer_references_prix_m2, tranche_surface)

FICHIER_VENTES = RACINE / "data" / "ventes.csv"
DOSSIER_MODELES = RACINE / "models"
ANNEE_TEST = 2024
GRAINE = 42

VAR_CATEGORIELLES = ["type_local", "code_departement"]
VAR_LOG = ["surface_reelle_bati", "surface_terrain", "prix_m2_commune"]
VAR_NUMERIQUES = ["nombre_pieces_principales", "latitude", "longitude"]


def metriques(y_vrai: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "MAE": round(float(mean_absolute_error(y_vrai, y_pred)), 0),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_vrai, y_pred))), 0),
        "R2": round(float(r2_score(y_vrai, y_pred)), 4),
        "MAPE_%": round(float(np.mean(np.abs(y_pred - y_vrai) / y_vrai) * 100), 2),
    }


def creer_ridge() -> Pipeline:
    preparation = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), VAR_CATEGORIELLES),
        ("logs", Pipeline([("log", FunctionTransformer(np.log1p)),
                           ("echelle", StandardScaler())]), VAR_LOG),
        ("numeriques", StandardScaler(), VAR_NUMERIQUES),
    ])
    return Pipeline([("preparation", preparation), ("modele", Ridge(alpha=1.0))])


def creer_xgboost(profondeur: int = 6) -> Pipeline:
    preparation = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), VAR_CATEGORIELLES),
        ("numeriques", "passthrough", VAR_LOG + VAR_NUMERIQUES),
    ])
    modele = XGBRegressor(n_estimators=600, learning_rate=0.05, max_depth=profondeur,
                          subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                          random_state=GRAINE, n_jobs=-1)
    return Pipeline([("preparation", preparation), ("modele", modele)])


def main() -> None:
    ventes = pd.read_csv(FICHIER_VENTES, dtype={"code_commune": str, "code_postal": str,
                                                "code_departement": str})
    ventes["annee"] = ventes["date_mutation"].str[:4].astype(int)

    train = ventes[ventes["annee"] < ANNEE_TEST].copy()
    test = ventes[ventes["annee"] == ANNEE_TEST].copy()
    if test.empty:
        raise SystemExit(f"Aucune vente {ANNEE_TEST} : vérifier data/raw/ et relancer la préparation.")
    print(f"Train (2021-{ANNEE_TEST - 1}) : {len(train)} ventes | Test ({ANNEE_TEST}) : {len(test)} ventes")

    references = calculer_references_prix_m2(train)
    train = ajouter_prix_m2_commune(train, references)
    test = ajouter_prix_m2_commune(test, references)

    X_train, X_test = train[FEATURES], test[FEATURES]
    y_train_log = np.log(train["valeur_fonciere"])
    y_test = test["valeur_fonciere"].to_numpy()

    annee_validation = ANNEE_TEST - 1
    sous_train = train[train["annee"] < annee_validation]
    validation = train[train["annee"] == annee_validation]
    references_val = calculer_references_prix_m2(sous_train)
    sous_train = ajouter_prix_m2_commune(sous_train, references_val)
    validation = ajouter_prix_m2_commune(validation, references_val)
    profondeurs = {}
    for profondeur in [2, 4, 6, 8, 10]:
        pipeline = creer_xgboost(profondeur)
        pipeline.fit(sous_train[FEATURES], np.log(sous_train["valeur_fonciere"]))
        pred_train = np.exp(pipeline.predict(sous_train[FEATURES]))
        pred_val = np.exp(pipeline.predict(validation[FEATURES]))
        profondeurs[profondeur] = {
            "MAE_train": metriques(sous_train["valeur_fonciere"].to_numpy(), pred_train)["MAE"],
            "MAE_validation": metriques(validation["valeur_fonciere"].to_numpy(), pred_val)["MAE"],
        }
    profondeur_retenue = min(profondeurs, key=lambda p: profondeurs[p]["MAE_validation"])
    print(f"\nProfondeur XGBoost (train 2021-{annee_validation - 1}, validation {annee_validation}) :")
    print(pd.DataFrame(profondeurs).T.to_string())
    print(f"Profondeur retenue : {profondeur_retenue}")

    resultats = {}

    pred_baseline = (X_test["prix_m2_commune"] * X_test["surface_reelle_bati"]).to_numpy()
    resultats["baseline_mediane_commune"] = metriques(y_test, pred_baseline)

    modeles = {"ridge": creer_ridge(), "xgboost": creer_xgboost(profondeur_retenue)}
    predictions = {}
    for nom, pipeline in modeles.items():
        pipeline.fit(X_train, y_train_log)
        predictions[nom] = np.exp(pipeline.predict(X_test))
        resultats[nom] = metriques(y_test, predictions[nom])

    print("\nMétriques sur le test 2024 (en euros) :")
    print(pd.DataFrame(resultats).T.to_string())

    meilleur = min(modeles, key=lambda n: resultats[n]["MAE"])
    print(f"\nModèle retenu : {meilleur}")

    ratio = y_test / predictions[meilleur]
    intervalle_80 = [round(float(np.quantile(ratio, 0.10)), 3), round(float(np.quantile(ratio, 0.90)), 3)]
    par_type = {
        t: metriques(y_test[masque], predictions[meilleur][masque])
        for t in ["Appartement", "Maison"]
        for masque in [(test["type_local"] == t).to_numpy()]
    }
    print(f"Intervalle 80 % du ratio prix réel / prix estimé : {intervalle_80}")

    references_finales = calculer_references_prix_m2(ventes)
    tout = ajouter_prix_m2_commune(ventes, references_finales)
    pipeline_final = creer_ridge() if meilleur == "ridge" else creer_xgboost(profondeur_retenue)
    pipeline_final.fit(tout[FEATURES], np.log(tout["valeur_fonciere"]))

    pieces = ventes.assign(tranche=ventes["surface_reelle_bati"].map(tranche_surface))
    pieces_par_surface = (pieces.groupby(["type_local", "tranche"])["nombre_pieces_principales"]
                          .median().round().astype(int))
    pieces_par_surface = {f"{t}|{s}": int(v) for (t, s), v in pieces_par_surface.items()}
    maisons_terrain = ventes[(ventes["type_local"] == "Maison") & (ventes["surface_terrain"] > 0)]
    terrain_median_maison = float(maisons_terrain["surface_terrain"].median())

    DOSSIER_MODELES.mkdir(exist_ok=True)
    artefact = {
        "pipeline": pipeline_final,
        "nom_modele": meilleur,
        "cible_log": True,
        "features": FEATURES,
        "references_prix_m2": references_finales,
        "pieces_par_surface": pieces_par_surface,
        "terrain_median_maison": terrain_median_maison,
        "metriques_test": resultats[meilleur],
        "intervalle_80": intervalle_80,
    }
    joblib.dump(artefact, DOSSIER_MODELES / "modele_prix.joblib")

    rapport = {
        "decoupage": f"temporel : train 2021-{ANNEE_TEST - 1}, test {ANNEE_TEST}",
        "cible": "log(valeur_fonciere), métriques recalculées en euros",
        "nb_lignes_train": int(len(train)),
        "nb_lignes_test": int(len(test)),
        "features": FEATURES,
        "metriques_test": resultats,
        "metriques_test_par_type": par_type,
        "experience_profondeur_xgboost": {
            "protocole": f"train 2021-{annee_validation - 1}, validation {annee_validation}, MAE en euros",
            "resultats": profondeurs,
            "profondeur_retenue": profondeur_retenue,
        },
        "intervalle_80_ratio_reel_sur_estime": intervalle_80,
        "modele_retenu": meilleur,
        "critere_choix": "MAE la plus faible sur le test",
        "modele_sauvegarde": f"{meilleur} ré-entraîné sur 2021-{ANNEE_TEST} ({len(ventes)} ventes)",
        "terrain_median_maison_m2": terrain_median_maison,
    }
    with open(DOSSIER_MODELES / "resultats_regression.json", "w", encoding="utf-8") as f:
        json.dump(rapport, f, ensure_ascii=False, indent=2)
    print("Sauvegardé : models/modele_prix.joblib, models/resultats_regression.json")


if __name__ == "__main__":
    main()
