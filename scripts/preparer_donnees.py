from pathlib import Path

import pandas as pd

RACINE = Path(__file__).resolve().parent.parent
DOSSIER_BRUT = RACINE / "data" / "raw"
FICHIER_VENTES = RACINE / "data" / "ventes.csv"
FICHIER_COMMUNES = RACINE / "data" / "communes.csv"

TYPES_LOGEMENT = ["Appartement", "Maison"]

PRIX_M2_MIN, PRIX_M2_MAX = 300, 8000
SURFACE_MIN, SURFACE_MAX = 10, 400
TERRAIN_MAX = 20_000
PRIX_MIN = 15_000

COLONNES_SORTIE = [
    "date_mutation", "valeur_fonciere", "type_local", "surface_reelle_bati",
    "nombre_pieces_principales", "surface_terrain", "code_commune", "nom_commune",
    "code_postal", "code_departement", "longitude", "latitude",
]


def lire_fichiers_bruts() -> pd.DataFrame:
    fichiers = sorted(DOSSIER_BRUT.glob("dvf_*.csv.gz"))
    if not fichiers:
        raise FileNotFoundError(f"Aucun fichier DVF dans {DOSSIER_BRUT} (lancer telecharger_dvf.py)")
    morceaux = []
    for f in fichiers:
        df = pd.read_csv(f, dtype={"code_postal": str, "code_commune": str,
                                   "code_departement": str, "id_parcelle": str,
                                   "code_nature_culture": str, "nature_culture_speciale": str,
                                   "code_nature_culture_speciale": str, "lot1_numero": str},
                         low_memory=False)
        print(f"  {f.name} : {len(df):>7} lignes")
        morceaux.append(df)
    return pd.concat(morceaux, ignore_index=True)


def afficher_filtre(nom: str, avant: int, apres: int, unite: str = "mutations") -> None:
    print(f"  - {nom:<62} : -{avant - apres:>6} {unite} (reste {apres})")


def main() -> None:
    print("Lecture des fichiers bruts :")
    brut = lire_fichiers_bruts()
    print(f"Total : {len(brut)} lignes brutes, {brut['id_mutation'].nunique()} mutations\n")

    print("Filtres au niveau des lignes / mutations :")
    n = brut["id_mutation"].nunique()
    df = brut[brut["nature_mutation"] == "Vente"].copy()
    afficher_filtre("nature_mutation != 'Vente'", n, df["id_mutation"].nunique())

    n = df["id_mutation"].nunique()
    df = df[df["valeur_fonciere"].notna()]
    afficher_filtre("valeur_fonciere manquante", n, df["id_mutation"].nunique())

    n = df["id_mutation"].nunique()
    mut_commerce = df.loc[df["type_local"] == "Local industriel. commercial ou assimilé", "id_mutation"]
    df = df[~df["id_mutation"].isin(mut_commerce)]
    afficher_filtre("mutation avec local commercial/industriel", n, df["id_mutation"].nunique())

    logements = df[df["type_local"].isin(TYPES_LOGEMENT)]
    cle_logement = ["id_mutation", "id_parcelle", "type_local", "surface_reelle_bati",
                    "nombre_pieces_principales", "lot1_numero"]
    logements_uniques = logements.drop_duplicates(subset=cle_logement)
    nb_logements = logements_uniques.groupby("id_mutation").size()
    n = df["id_mutation"].nunique()
    mut_sans_logement = n - nb_logements.size
    print(f"  - {'mutation sans appartement ni maison (terrain seul, garage…)':<62} : "
          f"-{mut_sans_logement:>6} mutations (reste {nb_logements.size})")
    mut_un_logement = nb_logements[nb_logements == 1].index
    afficher_filtre("mutation multi-logements (prix global de plusieurs biens)",
                    nb_logements.size, len(mut_un_logement))

    ventes = logements_uniques[logements_uniques["id_mutation"].isin(mut_un_logement)].copy()

    terrains = (df[df["id_mutation"].isin(mut_un_logement) & df["surface_terrain"].notna()]
                .drop_duplicates(subset=["id_mutation", "id_parcelle", "code_nature_culture",
                                         "code_nature_culture_speciale", "surface_terrain"])
                .groupby("id_mutation")["surface_terrain"].sum())
    ventes = ventes.drop(columns="surface_terrain").merge(
        terrains.rename("surface_terrain"), left_on="id_mutation", right_index=True, how="left")
    ventes["surface_terrain"] = ventes["surface_terrain"].fillna(0)

    print(f"\nFiltres au niveau des ventes (1 ligne = 1 logement) — départ : {len(ventes)} :")

    def filtrer(masque, nom):
        nonlocal ventes
        avant = len(ventes)
        ventes = ventes[masque(ventes)]
        afficher_filtre(nom, avant, len(ventes), "ventes")

    filtrer(lambda v: v["surface_reelle_bati"].notna() & (v["surface_reelle_bati"] > 0),
            "surface_reelle_bati manquante ou nulle")
    filtrer(lambda v: v["latitude"].notna() & v["longitude"].notna(), "coordonnées GPS manquantes")
    filtrer(lambda v: v["surface_reelle_bati"].between(SURFACE_MIN, SURFACE_MAX),
            f"surface hors [{SURFACE_MIN}, {SURFACE_MAX}] m²")
    filtrer(lambda v: v["valeur_fonciere"] >= PRIX_MIN, f"prix < {PRIX_MIN} €")
    prix_m2 = ventes["valeur_fonciere"] / ventes["surface_reelle_bati"]
    filtrer(lambda v: prix_m2.loc[v.index].between(PRIX_M2_MIN, PRIX_M2_MAX),
            f"prix/m² hors [{PRIX_M2_MIN}, {PRIX_M2_MAX}] €")
    filtrer(lambda v: v["surface_terrain"] <= TERRAIN_MAX, f"terrain > {TERRAIN_MAX} m²")
    filtrer(lambda v: v["nombre_pieces_principales"].fillna(0) >= 1, "nombre_pieces_principales manquant ou 0")

    ventes = ventes[COLONNES_SORTIE].sort_values("date_mutation").reset_index(drop=True)
    ventes["nombre_pieces_principales"] = ventes["nombre_pieces_principales"].astype(int)
    ventes.to_csv(FICHIER_VENTES, index=False)
    print(f"\n{len(ventes)} ventes retenues -> {FICHIER_VENTES.relative_to(RACINE)}")
    print(ventes.groupby([ventes["date_mutation"].str[:4], "type_local"]).size().unstack())

    ventes["prix_m2"] = ventes["valeur_fonciere"] / ventes["surface_reelle_bati"]
    communes = ventes.groupby("code_commune").agg(
        nom_commune=("nom_commune", "first"),
        code_postal=("code_postal", lambda s: s.mode().iloc[0] if s.notna().any() else ""),
        codes_postaux=("code_postal", lambda s: "|".join(sorted(s.dropna().unique()))),
        code_departement=("code_departement", "first"),
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
        nb_ventes=("valeur_fonciere", "size"),
        prix_m2_median=("prix_m2", "median"),
    ).reset_index()
    communes["prix_m2_median"] = communes["prix_m2_median"].round(0)
    communes.to_csv(FICHIER_COMMUNES, index=False)
    print(f"{len(communes)} communes -> {FICHIER_COMMUNES.relative_to(RACINE)}")


if __name__ == "__main__":
    main()
