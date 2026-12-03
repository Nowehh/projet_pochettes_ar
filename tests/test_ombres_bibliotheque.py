"""Tests des ajouts : ombres portées (rendu/ombres.py), bibliothèque de modèles existants
(generation/bibliotheque.py) et versions des objets générés (generation/generateur.py).
Aucun ne dépend de l'IA ni de la vraie bibliothèque (téléchargée, hors du dépôt)."""

import json
import time

import numpy as np
import pytest

from pochettes_ar.generation import composition as compo
from pochettes_ar.generation import ollama
from pochettes_ar.generation.bibliotheque import Bibliotheque, normaliser_requete
from pochettes_ar.generation.construction import construire
from pochettes_ar.generation.generateur import Generateur
from pochettes_ar.rendu.objet import ObjetRendu
from pochettes_ar.rendu.ombres import calculer_carte, pixels_pochette_ombre
from pochettes_ar.rendu.pipeline import DIRECTION_LUMIERE_OMBRES, Appel, Pipeline
from pochettes_ar.rendu.transformations import compose, echelle, rotation, translation
from pochettes_ar.scene.maillage import Materiau, Partie, charger_obj, ecrire_obj
from pochettes_ar.scene.primitives import boite, transformer
from tests.test_rendu import H, K, L, VUE_FACE

# --- Ombres ----------------------------------------------------------------------------------


def plateau_flottant():
    """Un plateau horizontal 0.4 x 0.4, à 0.2 au-dessus de la pochette."""
    m = transformer(boite(1, 1, 1), compose(translation(0, 0.2, 0), echelle(0.4, 0.02, 0.4)))
    return m.sommets, m.triangles


def test_carte_d_ombre():
    sommets, triangles = plateau_flottant()
    lumiere = np.array([0.0, 1.0, 0.0])  # lumière verticale : l'ombre tombe juste dessous
    carte, _ = calculer_carte(sommets, triangles, lumiere)
    sous = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, -0.1]])
    loin = np.array([[0.45, 0.0, 0.45], [-0.45, 0.0, 0.0]])
    dessus = np.array([[0.0, 0.21, 0.0]])
    assert (carte.visibilite(sous) == 0).all()  # sous le plateau : à l'ombre
    assert (carte.visibilite(loin) == 1).all()  # hors de l'ombre
    assert carte.visibilite(dessus, np.array([[0.0, 1.0, 0.0]]))[0] == 1  # pas d'auto-ombre (acné)
    # Bord de l'ombre : pénombre (PCF), visibilité strictement entre 0 et 1.
    bord = np.array([[x, 0.0, 0.0] for x in np.linspace(0.15, 0.25, 41)])
    v = carte.visibilite(bord)
    assert v[0] == 0 and v[-1] == 1 and ((v > 0) & (v < 1)).any()


def test_l_ombre_suit_la_direction_de_la_lumiere():
    sommets, triangles = plateau_flottant()
    lumiere = np.array([1.0, 1.0, 0.0])  # lumière à droite : l'ombre part vers la gauche
    carte, _ = calculer_carte(sommets, triangles, lumiere)
    assert carte.visibilite(np.array([[-0.2, 0.0, 0.0]]))[0] == 0
    assert carte.visibilite(np.array([[0.2, 0.0, 0.0]]))[0] == 1


def test_pochette_assombrie_sous_l_objet():
    m = transformer(boite(1, 1, 1), compose(translation(0, 0.2, 0), echelle(0.4, 0.02, 0.4)))
    objet = ObjetRendu.depuis_parties([Partie("plateau", m, Materiau("gris"))])
    vue = compose(VUE_FACE, rotation([1, 0, 0], np.radians(-50)))
    pipeline = Pipeline(L, H, K)
    fond = np.full((H, L, 3), 200, np.uint8)
    pipeline.ombres = False
    sans = pipeline.rendre(fond, [Appel(objet, vue)])
    pipeline.ombres = True
    avec = pipeline.rendre(fond, [Appel(objet, vue)])
    # Des pixels de la pochette, hors de l'objet, sont assombris ; sans ombres, aucun.
    hors_objet = pipeline.tampons.triangle < 0
    assert ((avec < fond).all(axis=2) & hors_objet).sum() > 50
    assert not ((sans < fond).all(axis=2) & hors_objet).any()


def test_receveur_compile_egal_au_calcul_numpy():
    """La boucle Numba du receveur (pixels_pochette_ombre) refait, pixel par pixel, le calcul
    vectorisé : intersection rayon-plan, puis CarteOmbre.visibilite. Mêmes pixels, même valeur."""
    sommets, triangles = plateau_flottant()
    carte, _ = calculer_carte(sommets, triangles, DIRECTION_LUMIERE_OMBRES)
    vue = compose(VUE_FACE, rotation([1, 0, 0], np.radians(-50)))
    K_inv = np.linalg.inv(K)
    ys, xs, vis = pixels_pochette_ombre(carte, vue, K_inv, L, H, np.ones((H, L), bool))
    assert len(ys) > 50 and (vis < 1).all()
    R, c = vue[:3, :3], vue[:3, 3]
    d = np.stack([xs, ys, np.ones_like(xs)], axis=1) @ K_inv.T
    t = (c @ R[:, 1]) / (d @ R[:, 1])
    points = (t[:, None] * d - c) @ R
    points[:, 1] = 0.0
    np.testing.assert_allclose(vis, carte.visibilite(points))


# --- Bibliothèque de modèles -----------------------------------------------------------------


@pytest.fixture
def petite_bibliotheque(tmp_path):
    """Deux « modèles » : une banane (pavé allongé jaune) et une voiture grise sans texture."""
    fiches = []
    for id_, nom, theme, dims, kd in (("nourriture/banana", "banana", "food", (0.3, 0.2, 1.0), (0.9, 0.8, 0.1)),
                                      ("voitures/basic_car", "basic car", "car vehicle", (0.5, 0.4, 1.0),
                                       (0.64, 0.64, 0.64))):
        chemin = tmp_path / "modeles" / f"{id_}.obj"
        chemin.parent.mkdir(parents=True, exist_ok=True)
        ecrire_obj(chemin, [Partie("p0", boite(*dims), Materiau(f"m_{nom.replace(' ', '_')}", kd=kd))])
        fiches.append({"id": id_, "nom": nom, "theme": theme, "triangles": 12, "dimensions": list(dims),
                       "fichier": f"modeles/{id_}.obj"})
    (tmp_path / "index.json").write_text(json.dumps({"modele_plongement": None, "modeles": fiches}))
    return Bibliotheque(tmp_path)


def test_recherche_par_les_mots(petite_bibliotheque):
    b = petite_bibliotheque
    assert [f["id"] for f in b.chercher("bananas")] == ["nourriture/banana"]  # pluriel
    assert [f["id"] for f in b.chercher("old red car")] == ["voitures/basic_car"]
    assert b.chercher("guitar") == []  # rien d'approchant : pas de faux ami
    # Nom composé : seul le dernier mot compte (« banana boat » est un bateau, pas une banane).
    assert b.chercher("banana boat") == [] and b.chercher("yellow banana")[0]["id"] == "nourriture/banana"
    assert [f["id"] for f in b.chercher("two Bananas")] == ["nourriture/banana"]  # nombre, majuscule


def test_requete_au_singulier():
    # L'IA de vision écrit parfois des pluriels : « men » ne trouvait pas « male standing ».
    assert normaliser_requete("four men") == "man" and normaliser_requete("Women") == "woman"
    assert normaliser_requete("berries boxes glasses trees") == "berry box glass tree"
    assert normaliser_requete("cactus bus") == "cactus bus"


def test_construction_avec_un_modele(petite_bibliotheque):
    piece = {"forme": "modele", "modele": "voitures/basic_car", "position": [0, 2, 0], "taille": [4, 4, 4],
             "rotation": [0, 0, 0], "couleur": "#ff0000", "brillance": 0.2, "tourne_sur_soi": "aucun"}
    objet, _ = construire(compo.valider({"nom": "v", "animation": "aucune", "pieces": [piece]}),
                          bibliotheque=petite_bibliotheque)
    dims = objet.sommets.max(axis=0) - objet.sommets.min(axis=0)
    # Proportions gardées (0.5 x 0.4 x 1, et non le cube demandé), plus grand côté = 0.6.
    assert np.allclose(dims / dims.max(), [0.5, 0.4, 1.0], atol=1e-6) and np.isclose(dims.max(), 0.6)
    assert np.allclose(objet.kd[0], [1, 0, 0])  # gris uniforme : teint de la couleur demandée
    # Modèle coloré : il garde ses couleurs ; modèle introuvable : une boîte à la place.
    banane = {**piece, "modele": "nourriture/banana"}
    inconnu = {**piece, "modele": "nourriture/licorne", "position": [5, 2, 0]}
    objet, _ = construire(compo.valider({"nom": "b", "animation": "aucune", "pieces": [banane, inconnu]}),
                          bibliotheque=petite_bibliotheque)
    assert np.allclose(objet.kd[0], [0.9, 0.8, 0.1]) and np.allclose(objet.kd[1], [1, 0, 0])


def test_composition_avec_bibliotheque_simulee(petite_bibliotheque, monkeypatch):
    reponses = iter([
        {"nom": "banane", "sujet_anglais": "banana", "parties": [{"partie": "banane", "anglais": "banana"}]},
        {"nom": "banane", "plan": ["banane"], "animation": "tourne", "pieces": [
            {"forme": "modele", "modele": "nourriture/banana", "position": [0, 1, 0], "taille": [3, 2, 9],
             "rotation": [0, 0, 0], "couleur": "#ffff00", "brillance": 0.1, "tourne_sur_soi": "aucun"},
            {"forme": "modele", "modele": "inventé/par_l_ia", "position": [0, 3, 0], "taille": [1, 1, 1],
             "rotation": [0, 0, 0], "couleur": "#ffff00", "brillance": 0.1, "tourne_sur_soi": "aucun"}]},
    ])
    consignes = []

    def fausse_discussion(modele, consigne, **options):
        consignes.append(consigne)
        return next(reponses)

    monkeypatch.setattr(ollama, "discuter", fausse_discussion)
    c = compo.composer_avec_bibliotheque("une banane jaune", ["#ffff00"], petite_bibliotheque, modele="faux")
    assert '"nourriture/banana"' in consignes[1]  # le candidat trouvé est proposé à l'IA
    assert [p["forme"] for p in c["pieces"]] == ["modele", "boite"]  # identifiant inventé -> boîte
    assert c["mode"] == "bibliotheque" and c["candidats"] == ["nourriture/banana"]


# --- Versions des objets générés --------------------------------------------------------------


def composition_de(nom):
    return {"nom": nom, "plan": [nom], "animation": "aucune", "pieces": [
        {"forme": "sphere", "position": [0, 1, 0], "taille": [2, 2, 2], "rotation": [0, 0, 0],
         "couleur": "#ff0000", "brillance": 0.2, "tourne_sur_soi": "aucun"}]}


def attendre(generateur):
    for _ in range(200):
        resultats = generateur.termines()
        if resultats:
            return resultats[0]
        time.sleep(0.01)
    raise AssertionError("la génération n'a pas fini")


def test_regenerer_et_changer_de_version(tmp_path):
    compteur = iter(range(100))
    composeurs = {mode: (lambda d, c, **_: composition_de(f"objet {next(compteur)}"))
                  for mode in ("bibliotheque", "primitives")}
    premiere = lambda image: ({"titre": "Album", "description": "un objet", "couleurs": [],
                               "composition": composition_de("objet initial")}, "")
    g = Generateur(tmp_path, generer_=premiere, mode="primitives", composeurs=composeurs)
    g.lancer("p1", np.full((600, 600, 3), 100, np.uint8))
    assert attendre(g).titre_affiche == "Album"
    assert g.changer_version("p1") is None  # une seule version

    assert g.regenerer("p1")
    r = attendre(g)
    assert r.regeneration and r.infos["composition"]["nom"] == "objet 0"
    assert r.titre_affiche == "Album [v2/2]" and r.infos["composition"]["mode"] == "primitives"
    assert (tmp_path / "pochettes" / "p1" / "objet.obj").exists()  # objet choisi, en OBJ
    assert charger_obj(tmp_path / "pochettes" / "p1" / "objet.obj")

    r = g.changer_version("p1")  # retour à la première, sans IA
    assert r.infos["composition"]["nom"] == "objet initial" and r.titre_affiche == "Album [v1/2]"
    # Le choix est enregistré : il revient au lancement suivant.
    ((cache, _),) = Generateur(tmp_path, mode="primitives").charger_cache()
    assert cache.infos["composition"]["nom"] == "objet initial" and len(cache.infos["versions"]) == 2
    g.arreter()


def test_ancien_cache_sans_versions(tmp_path):
    dossier = tmp_path / "pochettes" / "ancienne"
    dossier.mkdir(parents=True)
    (dossier / "pochette.json").write_text(json.dumps({"titre": "Vieux", "composition": composition_de("vieux")}))
    import cv2

    cv2.imwrite(str(dossier / "reference.jpg"), np.full((60, 60, 3), 90, np.uint8))
    ((r, _),) = Generateur(tmp_path, mode="primitives").charger_cache()
    assert r.titre_affiche == "Vieux" and r.infos["composition"]["nom"] == "vieux"


def test_changer_de_mode(tmp_path):
    g = Generateur(tmp_path, mode="bibliotheque")
    assert g.changer_mode() == "primitives" and g.changer_mode() == "bibliotheque"
    g.arreter()


def test_lumiere_des_ombres():
    assert DIRECTION_LUMIERE_OMBRES[1] > 0  # elle vient d'au-dessus de la pochette


def test_arranger_les_erreurs_habituelles_de_l_ia(petite_bibliotheque):
    """Ce que l'IA a produit pour Abbey Road : une dalle pour le passage piéton, des modèles à
    la taille de leurs proportions, empilés au même endroit."""
    def piece(forme, modele, taille, position=(0, 0.5, 0)):
        return {"forme": forme, "modele": modele, "position": list(position), "taille": list(taille),
                "rotation": [0, 0, 0], "couleur": "#000000", "brillance": 0.2, "tourne_sur_soi": "aucun"}
    c = {"nom": "x", "animation": "aucune", "pieces": [
        piece("modele", "voitures/basic_car", (0.5, 0.4, 1.0)),
        piece("modele", "nourriture/banana", (0.3, 0.2, 1.0)),
        piece("boite", "", (10, 0.4, 10), (0, 0.2, 0)),  # le « sol »
        piece("sphere", "", (1, 1, 1), (0, 8, 0))]}
    c = compo.arranger(c, petite_bibliotheque)
    assert [p["forme"] for p in c["pieces"]] == ["modele", "modele", "sphere"]  # plus de dalle
    voiture, banane = c["pieces"][:2]
    assert max(voiture["taille"]) == pytest.approx(compo.TAILLE_MODELES)  # agrandis ensemble
    assert max(banane["taille"]) == pytest.approx(compo.TAILLE_MODELES)
    # Côte à côte le long de x, posés au sol, sans se toucher.
    assert voiture["position"][0] + voiture["taille"][0] / 2 < banane["position"][0] - banane["taille"][0] / 2
    assert voiture["position"][1] == pytest.approx(voiture["taille"][1] / 2)
