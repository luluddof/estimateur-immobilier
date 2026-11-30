from pathlib import Path
import urllib.request

DEPARTEMENTS = ["90", "25", "70"]
ANNEES = [2021, 2022, 2023, 2024]
URL = "https://files.data.gouv.fr/geo-dvf/latest/csv/{annee}/departements/{dep}.csv.gz"

DOSSIER = Path(__file__).resolve().parent.parent / "data" / "raw"


def main():
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for annee in ANNEES:
        for dep in DEPARTEMENTS:
            cible = DOSSIER / f"dvf_{annee}_{dep}.csv.gz"
            if cible.exists():
                print(f"déjà présent : {cible.name}")
                continue
            url = URL.format(annee=annee, dep=dep)
            print(f"téléchargement : {url}")
            urllib.request.urlretrieve(url, cible)


if __name__ == "__main__":
    main()
