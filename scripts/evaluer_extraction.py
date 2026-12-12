from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
import unicodedata
from collections import defaultdict
from datetime import datetime
from pathlib import Path

RACINE = Path(__file__).resolve().parent.parent
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

CHEMIN_ANNONCES = RACINE / "data" / "annonces.jsonl"
DOSSIER_RESULTATS = RACINE / "resultats"

CHAMPS = ["type_bien", "surface_m2", "nb_pieces", "commune", "code_postal",
          "exterieur", "surface_terrain_m2", "prix_annonce"]
CHAMPS_NUM_TOLERANCE = {"surface_m2", "surface_terrain_m2", "prix_annonce"}
TOLERANCE = 0.05
DIFFICULTES = ["facile", "moyen", "piege"]


def normaliser_commune(nom: str | None) -> str | None:
    if nom is None:
        return None
    s = unicodedata.normalize("NFKD", str(nom))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"[-'’_.]", " ", s)
    s = re.sub(r"\bst\b", "saint", s)
    s = re.sub(r"\bste\b", "sainte", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def _en_nombre(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def comparer_champ(champ: str, attendu, predit) -> dict:
    if attendu is None or predit is None:
        egal = attendu is None and (predit is None or (isinstance(predit, str) and not predit.strip()))
        return {"ok": egal, "exact": egal}

    if champ in CHAMPS_NUM_TOLERANCE or champ == "nb_pieces":
        a, p = _en_nombre(attendu), _en_nombre(predit)
        if a is None or p is None:
            return {"ok": False, "exact": False}
        exact = abs(a - p) < 1e-9
        if champ == "nb_pieces":
            return {"ok": exact, "exact": exact}
        ok = exact or (a != 0 and abs(p - a) / abs(a) <= TOLERANCE)
        return {"ok": ok, "exact": exact}

    if champ == "commune":
        exact = str(attendu).strip() == str(predit).strip()
        return {"ok": normaliser_commune(attendu) == normaliser_commune(predit), "exact": exact}

    if champ == "code_postal":
        a = re.sub(r"\s", "", str(attendu))
        p = re.sub(r"\s", "", str(predit))
        return {"ok": a == p, "exact": a == p}

    ok = str(attendu).strip().lower() == str(predit).strip().lower()
    return {"ok": ok, "exact": str(attendu) == str(predit)}


def comparer_annonce(attendu: dict, predit: dict | None) -> dict:
    res = {}
    for champ in CHAMPS:
        a = attendu.get(champ)
        if predit is None:
            res[champ] = {"ok": False, "exact": False, "attendu": a, "predit": None}
        else:
            p = predit.get(champ)
            r = comparer_champ(champ, a, p)
            res[champ] = {**r, "attendu": a, "predit": p}
    return {"champs": res,
            "tout_ok": predit is not None and all(r["ok"] for r in res.values()),
            "valide": predit is not None}


def agreger(resultats: list[dict]) -> dict:
    def _calc(sous: list[dict]) -> dict:
        n = len(sous)
        if n == 0:
            return {"n": 0}
        m = {"n": n,
             "taux_json_valide": sum(r["comparaison"]["valide"] for r in sous) / n,
             "annonce_entierement_correcte": sum(r["comparaison"]["tout_ok"] for r in sous) / n,
             "par_champ": {}}
        for champ in CHAMPS:
            ok = sum(r["comparaison"]["champs"][champ]["ok"] for r in sous) / n
            ex = sum(r["comparaison"]["champs"][champ]["exact"] for r in sous) / n
            m["par_champ"][champ] = {"exactitude": ok, "exact_strict": ex}
        m["moyenne_champs"] = sum(v["exactitude"] for v in m["par_champ"].values()) / len(CHAMPS)
        return m

    groupes = defaultdict(list)
    for r in resultats:
        groupes[r.get("difficulte", "?")].append(r)
    return {"global": _calc(resultats),
            "par_difficulte": {d: _calc(groupes[d]) for d in DIFFICULTES + sorted(set(groupes) - set(DIFFICULTES))
                               if groupes.get(d)}}


def _pct(x):
    return "  -  " if x is None else f"{100 * x:5.1f}%"


def afficher_tableau_champs(metriques_par_mode: dict[str, dict]) -> None:
    modes = list(metriques_par_mode)
    largeur = 22
    print("\nExactitude par champ (numériques : ±5 % ; entre parenthèses : strict)")
    print("champ".ljust(largeur) + "".join(m.center(18) for m in modes))
    print("-" * (largeur + 18 * len(modes)))
    for champ in CHAMPS:
        ligne = champ.ljust(largeur)
        for m in modes:
            pc = metriques_par_mode[m]["global"]["par_champ"][champ]
            cell = _pct(pc["exactitude"])
            if champ in CHAMPS_NUM_TOLERANCE or champ == "commune":
                cell += f" ({_pct(pc['exact_strict']).strip()})"
            ligne += cell.center(18)
        print(ligne)
    print("-" * (largeur + 18 * len(modes)))
    for cle, lib in [("moyenne_champs", "moyenne des champs"),
                     ("taux_json_valide", "JSON valides"),
                     ("annonce_entierement_correcte", "annonces 100 % justes")]:
        print(lib.ljust(largeur) + "".join(_pct(metriques_par_mode[m]["global"][cle]).center(18) for m in modes))


def afficher_tableau_difficulte(metriques_par_mode: dict[str, dict]) -> None:
    modes = list(metriques_par_mode)
    print("\nPar niveau de difficulté (moyenne des champs / annonces 100 % justes)")
    print("difficulté".ljust(14) + "".join(m.center(28) for m in modes))
    diffs = []
    for m in modes:
        for d in metriques_par_mode[m]["par_difficulte"]:
            if d not in diffs:
                diffs.append(d)
    for d in diffs:
        ligne = d.ljust(14)
        for m in modes:
            md = metriques_par_mode[m]["par_difficulte"].get(d)
            ligne += (f"{_pct(md['moyenne_champs'])} / {_pct(md['annonce_entierement_correcte'])} (n={md['n']})"
                      if md else "-").center(28)
        print(ligne)


def charger_annonces(chemin: Path = CHEMIN_ANNONCES) -> list[dict]:
    with open(chemin, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def _vers_dict(obj) -> dict:
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "dict"):
        return obj.dict()
    if isinstance(obj, dict):
        return obj
    raise TypeError(f"Sortie inattendue de extraire() : {type(obj).__name__}")


def _type_echec(exc: Exception) -> str:
    nom = type(exc).__name__
    if "Validation" in nom or isinstance(exc, json.JSONDecodeError):
        return "json_invalide"
    return "erreur_appel"


def evaluer_mode(annonces, few_shot: bool, modele: str | None, delai: float) -> dict:
    from src.extraction import extraire_avec_infos

    mode = "few_shot" if few_shot else "zero_shot"
    resultats, erreurs = [], []
    nb_echecs = defaultdict(int)
    tokens_entree, tokens_sortie = [], []
    for i, ann in enumerate(annonces):
        if i > 0 and delai > 0:
            time.sleep(delai)
        t0 = time.time()
        predit, echec = None, None
        try:
            objet, infos = extraire_avec_infos(ann["texte"], few_shot=few_shot, modele=modele)
            predit = _vers_dict(objet)
            if infos.get("tokens_entree") is not None:
                tokens_entree.append(infos["tokens_entree"])
                tokens_sortie.append(infos.get("tokens_sortie") or 0)
        except Exception as exc:
            echec = {"type": _type_echec(exc), "exception": type(exc).__name__,
                     "message": str(exc)[:1000], "trace": traceback.format_exc(limit=3)[-1500:]}
            nb_echecs[echec["type"]] += 1
        duree = time.time() - t0

        comp = comparer_annonce(ann["attendu"], predit)
        resultats.append({"id": ann["id"], "difficulte": ann.get("difficulte", "?"),
                          "comparaison": comp, "predit": predit, "duree_s": round(duree, 2)})
        champs_faux = [c for c, r in comp["champs"].items() if not r["ok"]]
        if echec or champs_faux:
            erreurs.append({"id": ann["id"], "difficulte": ann.get("difficulte"), "note": ann.get("note"),
                            "texte": ann["texte"], "echec": echec,
                            "champs_faux": {c: {"attendu": comp["champs"][c]["attendu"],
                                                "predit": comp["champs"][c]["predit"]}
                                            for c in champs_faux} if not echec else None})
        etat = "ECHEC " + echec["type"] if echec else ("OK" if comp["tout_ok"] else f"faux: {', '.join(champs_faux)}")
        print(f"  [{mode}] annonce {ann['id']:>2} ({ann.get('difficulte', '?'):6}) {duree:5.1f}s  {etat}")

    metriques = agreger(resultats)
    metriques["global"]["echecs"] = dict(nb_echecs)
    if tokens_entree:
        metriques["global"]["tokens_entree_moyen"] = round(sum(tokens_entree) / len(tokens_entree), 1)
        metriques["global"]["tokens_sortie_moyen"] = round(sum(tokens_sortie) / len(tokens_sortie), 1)
    durees = [r["duree_s"] for r in resultats]
    metriques["global"]["duree_moyenne_s"] = round(sum(durees) / len(durees), 2) if durees else None
    return {"mode": mode, "modele": modele or "defaut", "date": datetime.now().isoformat(timespec="seconds"),
            "n_annonces": len(annonces), "metriques": metriques,
            "erreurs": erreurs, "details": resultats}


def nom_fichier(mode: str, modele: str | None) -> Path:
    m = re.sub(r"[^A-Za-z0-9._-]+", "-", modele or "defaut").strip("-")
    return DOSSIER_RESULTATS / f"extraction_{mode}_{m}.json"


def main(argv=None) -> int:
    for flux in (sys.stdout, sys.stderr):
        try:
            flux.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description="Évalue l'extraction LLM sur data/annonces.jsonl")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--few-shot", action="store_true", help="few-shot uniquement")
    g.add_argument("--zero-shot", action="store_true", help="zero-shot uniquement")
    p.add_argument("--limite", type=int, default=None, help="ne tester que les N premières annonces")
    p.add_argument("--modele", default=None, help="nom du modèle (sinon défaut de src.llm)")
    p.add_argument("--delai", type=float, default=2.0, help="pause en secondes entre deux appels (défaut 2)")
    p.add_argument("--fichier", type=Path, default=CHEMIN_ANNONCES, help="jeu d'annonces JSONL")
    p.add_argument("--self-test", action="store_true", help="teste les fonctions de métriques, sans LLM")
    args = p.parse_args(argv)

    if args.self_test:
        return self_test()

    annonces = charger_annonces(args.fichier)
    if args.limite:
        annonces = annonces[:args.limite]
    modes = [True] if args.few_shot else [False] if args.zero_shot else [False, True]

    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    metriques_par_mode = {}
    for few in modes:
        print(f"\n=== {'few-shot' if few else 'zero-shot'} — {len(annonces)} annonces — modèle {args.modele or 'défaut'} ===")
        rapport = evaluer_mode(annonces, few, args.modele, args.delai)
        chemin = nom_fichier(rapport["mode"], args.modele)
        with open(chemin, "w", encoding="utf-8") as f:
            json.dump(rapport, f, ensure_ascii=False, indent=2)
        print(f"  -> {chemin}  ({len(rapport['erreurs'])} annonces avec erreurs)")
        metriques_par_mode[rapport["mode"]] = rapport["metriques"]

    afficher_tableau_champs(metriques_par_mode)
    afficher_tableau_difficulte(metriques_par_mode)
    return 0


def self_test() -> int:
    import copy
    annonces = charger_annonces()
    assert len(annonces) >= 30, "au moins 30 annonces attendues"
    ids = [a["id"] for a in annonces]
    assert len(set(ids)) == len(ids), "ids dupliqués"
    for a in annonces:
        assert set(a["attendu"]) == set(CHAMPS), f"annonce {a['id']} : champs {set(a['attendu']) ^ set(CHAMPS)}"
        assert a["difficulte"] in DIFFICULTES, a["id"]
        assert a["attendu"]["type_bien"] in ("Appartement", "Maison"), a["id"]
        assert a["attendu"]["exterieur"] in ("aucun", "balcon", "terrasse", "jardin"), a["id"]

    res = [{"difficulte": a["difficulte"], "comparaison": comparer_annonce(a["attendu"], a["attendu"])}
           for a in annonces]
    m = agreger(res)["global"]
    assert m["annonce_entierement_correcte"] == 1.0 and m["taux_json_valide"] == 1.0
    assert all(v["exactitude"] == 1.0 and v["exact_strict"] == 1.0 for v in m["par_champ"].values())

    base = copy.deepcopy(next(a["attendu"] for a in annonces if a["id"] == 17))
    alt = dict(base, commune="LUXEUIL LES BAINS",
               surface_m2=base["surface_m2"] * 1.04,
               prix_annonce=base["prix_annonce"] * 1.06,
               nb_pieces=base["nb_pieces"] + 1,
               code_postal=None,
               exterieur="Jardin")
    c = comparer_annonce(base, alt)["champs"]
    attendus = {"type_bien": True, "commune": True, "surface_m2": True, "prix_annonce": False,
                "nb_pieces": False, "code_postal": False, "exterieur": True, "surface_terrain_m2": True}
    for champ, ok in attendus.items():
        assert c[champ]["ok"] is ok, (champ, c[champ])
    assert c["commune"]["exact"] is False and c["surface_m2"]["exact"] is False

    base = next(a["attendu"] for a in annonces if a["id"] == 24)
    assert comparer_champ("commune", None, "Belfort")["ok"] is False
    assert comparer_annonce(base, dict(base, commune="Belfort"))["tout_ok"] is False
    assert comparer_annonce(base, dict(base))["tout_ok"] is True
    echec = comparer_annonce(base, None)
    assert echec["valide"] is False and not any(r["ok"] for r in echec["champs"].values())

    res2 = [{"difficulte": "facile", "comparaison": comparer_annonce(annonces[0]["attendu"], annonces[0]["attendu"])},
            {"difficulte": "piege", "comparaison": comparer_annonce(annonces[1]["attendu"], annonces[1]["attendu"])},
            {"difficulte": "piege", "comparaison": comparer_annonce(annonces[2]["attendu"], None)}]
    m2 = agreger(res2)
    assert abs(m2["global"]["taux_json_valide"] - 2 / 3) < 1e-9
    assert m2["par_difficulte"]["piege"]["annonce_entierement_correcte"] == 0.5
    assert m2["par_difficulte"]["facile"]["annonce_entierement_correcte"] == 1.0

    assert normaliser_commune("Luxeuil-lès-Bains") == normaliser_commune("luxeuil les bains")
    assert normaliser_commune("HÉRICOURT") == "hericourt"
    assert normaliser_commune("Besançon ") == normaliser_commune("Besancon")

    afficher_tableau_champs({"attendu=attendu": agreger(res), "mixte": m2})
    afficher_tableau_difficulte({"attendu=attendu": agreger(res), "mixte": m2})
    print("\nself-test OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
