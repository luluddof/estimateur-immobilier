import argparse
import json
import sys
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from src.modele import predire_prix, verdict

FICHIER_ANNONCES = RACINE / "data" / "annonces.jsonl"
DOSSIER_RESULTATS = RACINE / "resultats"


def estimer(champs: dict):
    try:
        prix = predire_prix(champs)
    except ValueError as exc:
        return None, None, str(exc)
    avis = verdict(champs["prix_annonce"], prix) if champs.get("prix_annonce") else None
    return prix, avis, None


def main(argv=None) -> int:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description="Impact des erreurs d'extraction sur le prix estimé")
    p.add_argument("--resultats", type=Path, default=DOSSIER_RESULTATS / "extraction_few_shot_defaut.json")
    args = p.parse_args(argv)

    annonces = {}
    with open(FICHIER_ANNONCES, encoding="utf-8") as f:
        for ligne in f:
            if ligne.strip():
                a = json.loads(ligne)
                annonces[a["id"]] = a
    with open(args.resultats, encoding="utf-8") as f:
        rapport = json.load(f)

    lignes = []
    for detail in rapport["details"]:
        annonce = annonces[detail["id"]]
        prix_ref, avis_ref, err_ref = estimer(annonce["attendu"])
        if detail["predit"] is None:
            prix_llm, avis_llm, err_llm = None, None, "extraction échouée"
        else:
            prix_llm, avis_llm, err_llm = estimer(detail["predit"])
        ecart = None
        if prix_ref and prix_llm:
            ecart = round(100 * (prix_llm - prix_ref) / prix_ref, 1)
        lignes.append({
            "id": detail["id"], "difficulte": annonce.get("difficulte"),
            "prix_affiche": annonce["attendu"].get("prix_annonce"),
            "prix_estime_annotation": prix_ref, "prix_estime_llm": prix_llm,
            "ecart_pct": ecart, "verdict_annotation": avis_ref, "verdict_llm": avis_llm,
            "erreur_annotation": err_ref, "erreur_llm": err_llm,
        })

    estimables = [l for l in lignes if l["prix_estime_annotation"]]
    comparables = [l for l in estimables if l["ecart_pct"] is not None]
    identiques = [l for l in comparables if l["ecart_pct"] == 0]
    avec_verdict = [l for l in comparables if l["verdict_annotation"]]
    verdicts_egaux = [l for l in avec_verdict if l["verdict_annotation"] == l["verdict_llm"]]
    ecarts_abs = sorted(abs(l["ecart_pct"]) for l in comparables)

    synthese = {
        "fichier_extraction": args.resultats.name,
        "annonces": len(lignes),
        "estimables_avec_annotation": len(estimables),
        "estimables_avec_extraction_llm": len(comparables),
        "prix_identique": len(identiques),
        "ecart_abs_median_pct": ecarts_abs[len(ecarts_abs) // 2] if ecarts_abs else None,
        "ecart_abs_max_pct": ecarts_abs[-1] if ecarts_abs else None,
        "verdicts_comparables": len(avec_verdict),
        "verdicts_identiques": len(verdicts_egaux),
        "repartition_verdicts_annotation": {
            v: sum(1 for l in estimables if l["verdict_annotation"] == v)
            for v in ["sous-évaluée", "dans la norme", "sur-évaluée"]
        },
    }

    print(f"{'id':>3} {'diff.':7} {'affiché':>9} {'estimé (annot.)':>16} {'estimé (LLM)':>13} {'écart':>7}  verdict annot. / LLM")
    for l in lignes:
        def f(x):
            return f"{x:,.0f}".replace(",", " ") if isinstance(x, (int, float)) else "-"
        ecart = f"{l['ecart_pct']:+.1f}%" if l["ecart_pct"] is not None else "-"
        print(f"{l['id']:>3} {str(l['difficulte']):7} {f(l['prix_affiche']):>9} {f(l['prix_estime_annotation']):>16} "
              f"{f(l['prix_estime_llm']):>13} {ecart:>7}  {l['verdict_annotation'] or '-'} / {l['verdict_llm'] or l['erreur_llm'] or '-'}")
    print()
    print(json.dumps(synthese, ensure_ascii=False, indent=2))

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    with open(DOSSIER_RESULTATS / "chaine_complete.json", "w", encoding="utf-8") as f:
        json.dump({"synthese": synthese, "annonces": lignes}, f, ensure_ascii=False, indent=2)
    print("-> resultats/chaine_complete.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
