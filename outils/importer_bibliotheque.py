"""Construit la bibliothèque de modèles 3D existants (bibliotheque/), dans laquelle l'IA pioche
pour composer l'objet d'une pochette inconnue (pochettes_ar/generation/bibliotheque.py).

Source : les packs « low poly » de Quaternius, hébergés par OpenGameArt, sous licence CC0
(domaine public : utilisation libre, sans attribution obligatoire). Ce sont des modèles
simples (quelques centaines à quelques milliers de triangles), en OBJ + MTL, exportés de
Blender avec Y vers le haut et l'avant vers +Z, comme notre repère.

Pour chaque modèle :
    1. lecture par NOTRE chargeur OBJ (pochettes_ar/scene/maillage.py) ;
    2. tri : trop de triangles -> écarté (le rendu doit rester temps réel) ; on garde au plus
       quelques variantes d'un même objet (Tree_1 … Tree_10) ;
    3. normalisation : centré sur l'origine, plus grande dimension = 1 (comme les primitives
       de construction.py, qui tiennent dans le cube [-0.5, 0.5]³) ;
    4. écriture dans bibliotheque/modeles/<pack>/<nom>.obj (+ .mtl, + texture éventuelle) ;
    5. fiche dans bibliotheque/index.json : nom lisible, mots-clés, dimensions, triangles ;
    6. si Ollama a un modèle de plongements (embeddinggemma, sinon nomic-embed-text), un
       vecteur par fiche dans bibliotheque/vecteurs.npy, pour la recherche par le sens (sinon,
       recherche par mots).

Lancement : uv run python -m outils.importer_bibliotheque
(télécharge ~330 Mo d'archives dans bibliotheque/telechargements/, ignoré par git ; quelques
minutes). Relancer est sans risque : les archives déjà là ne sont pas retéléchargées.
"""

import argparse
import json
import re
import shutil
import tempfile
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from pochettes_ar.generation import ollama
from pochettes_ar.generation.bibliotheque import PLONGEMENTS, Bibliotheque, texte_fiche
from pochettes_ar.rendu.transformations import compose, echelle, translation
from pochettes_ar.scene.maillage import Partie, charger_obj, ecrire_obj
from pochettes_ar.scene.primitives import transformer

RACINE = Path(__file__).resolve().parent.parent
DOSSIER = RACINE / "bibliotheque"
BASE = "https://opengameart.org/sites/default/files/"
# OpenGameArt refuse les clients sans navigateur déclaré : on se présente comme tel.
USER_AGENT = "Mozilla/5.0 (Macintosh) pochettes-ar/0.3 (projet de cours d'informatique graphique)"

# (dossier, archive sur OpenGameArt, mots-clés du thème, page d'origine)
PACKS = [
    ("nourriture", "ultimate_food_pack_by_quaternius.zip", "food", "low-poly-food-pack"),
    ("nature", "ultimate_nature_pack_by_quaternius_1.zip", "nature plant", "low-poly-nature-pack-1"),
    ("objets_rpg", "ultimate_rpg_items_pack_by_quaternius_0.zip", "item", "low-poly-rpg-pack"),
    ("voitures", "Car%20Pack.zip", "car vehicle", "lowpoly-cars"),
    ("meubles", "Furniture%20Pack%20by%20%40Quaternius.zip", "furniture", "furniture-low-poly"),
    ("interieur", "ultimate_house_interior_pack_-_june_2020.zip", "house interior object", "lowpoly-house-interior-pack"),
    ("personnages", "Posed%20Background%20Characters%20by%20%40Quaternius.zip", "person human character", "lowpoly-posed-humans"),
    ("animaux", "Animals%20Pack%20by%20Quaternius.zip", "animal", "5-low-poly-animals"),
    ("ferme", "Farm%20Animals%20by%20%40Quaternius.zip", "farm animal", "lowpoly-animated-farm-animal-pack"),
    ("espace", "SpacePack.zip", "space", "low-poly-space-assets"),
    ("vaisseaux", "ultimate_spaceships_-_may_2021.zip", "spaceship space", "lowpoly-spaceships-pack"),
    ("bateaux", "Ships%20by%20%40Quaternius.zip", "ship boat", "lowpoly-ship-pack"),
    ("survie", "survival_pack_-_sept_2020.zip", "survival tool", "lowpoly-survival-pack"),
    ("pirates", "Pirate%20Pack%20by%20Quaternius%20-.zip", "pirate", "low-poly-pirate-pack"),
    ("fantastique", "fantasy_props_megakitstandard.zip", "fantasy prop", "fantasy-props-megakit"),
    ("desert", "DesertPack.zip", "desert", "low-poly-desert-assets"),
    ("poissons", "Animated%20Fish%20Pack%20by%20%40Quaternius.zip", "fish sea animal", "animated-fish"),
    ("cultures", "nature_crops_pack_by_quaternius.zip", "crop plant farm", "lowpoly-crops-pack"),
]

MAX_TRIANGLES = 4000  # au-delà, le modèle coûterait trop cher à rasteriser à chaque image
MAX_VARIANTES = 3  # Tree_1, Tree_2, Tree_3 gardés ; Tree_4 … écartés


def telecharger(archive, dossier):
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / urllib.parse.unquote(archive).replace(" ", "_").replace("@", "")
    if not chemin.exists():
        print(f"  téléchargement de {chemin.name}…")
        req = urllib.request.Request(BASE + archive, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=600) as reponse, open(chemin, "wb") as f:
            shutil.copyfileobj(reponse, f)
    return chemin


def nom_lisible(fichier):
    """« BirchTree_Autumn_3 » -> « birch tree autumn 3 »."""
    nom = re.sub(r"([a-z])([A-Z])", r"\1 \2", Path(fichier).stem)
    return " ".join(re.sub(r"[_\-.()]+", " ", nom).lower().split())


def base_variante(nom):
    """« tree 3 » et « tree 10 » -> « tree » : pour limiter le nombre de variantes."""
    return re.sub(r"(\s+\d+|\s+[a-z])$", "", re.sub(r"\s+\d+$", "", nom))


def _extraire(z, membre, destination):
    """Copie un membre de l'archive sous un nom simple (pas de chemin venu de l'archive)."""
    cible = destination / Path(membre).name
    with z.open(membre) as source, open(cible, "wb") as f:
        shutil.copyfileobj(source, f)
    return cible


def importer_pack(dossier_pack, archive, theme, fiches, vus):
    noms_utilises = set()
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        membres = z.namelist()
        par_nom = {Path(m).name.lower(): m for m in membres}
        objs = sorted(m for m in membres if m.lower().endswith(".obj") and "__macosx" not in m.lower())
        for membre in objs:
            nom = nom_lisible(membre)
            if not nom or nom in noms_utilises:
                continue
            base = (dossier_pack.name, base_variante(nom))
            if vus.get(base, 0) >= MAX_VARIANTES:
                continue
            for f in tmp.iterdir():
                f.unlink()
            chemin_obj = _extraire(z, membre, tmp)
            # Le .mtl (et les textures qu'il cite) doivent être à côté du .obj.
            for ligne in chemin_obj.read_text(errors="replace").splitlines():
                if ligne.startswith("mtllib"):
                    mtl = par_nom.get(Path(ligne.split(None, 1)[1].strip().replace("\\", "/")).name.lower())
                    if mtl:
                        _extraire(z, mtl, tmp)
            try:
                parties = charger_obj(chemin_obj)
            except (ValueError, IndexError, UnicodeDecodeError) as erreur:
                print(f"    illisible, ignoré : {membre} ({erreur})")
                continue
            triangles = sum(len(p.maillage.triangles) for p in parties)
            if not parties or triangles == 0 or triangles > MAX_TRIANGLES:
                continue

            # Orientation : certains modèles sont « retournés » (exportés avec une échelle
            # négative) : triangles et normales tournés vers l'intérieur. Notre élimination des
            # faces arrière montrerait alors l'intérieur, et la carte d'ombre les ombrerait
            # eux-mêmes. Le volume signé (somme des a·(b×c) / 6, théorème de la divergence)
            # est négatif dans ce cas : on inverse le sens des triangles et les normales.
            for p in parties:
                m = p.maillage
                a, b, c = (m.sommets[m.triangles[:, j]] for j in range(3))
                if np.einsum("ij,ij->i", a, np.cross(b, c)).sum() < 0:
                    m.triangles = m.triangles[:, ::-1].copy()
                    m.normales = -m.normales

            # Normalisation : centre de la boîte englobante à l'origine, plus grand côté = 1.
            tous = np.concatenate([p.maillage.sommets for p in parties])
            mini, maxi = tous.min(axis=0), tous.max(axis=0)
            k = 1.0 / max(float((maxi - mini).max()), 1e-9)
            N = compose(echelle(k, k, k), translation(*-(mini + maxi) / 2))

            sortie = DOSSIER / "modeles" / dossier_pack.name
            sortie.mkdir(parents=True, exist_ok=True)
            fichier = re.sub(r"[^a-z0-9]+", "_", nom).strip("_")
            nouvelles = []
            for i, p in enumerate(parties):
                m = p.materiau
                m.nom = f"m{i}_{re.sub(r'[^A-Za-z0-9]+', '_', m.nom)}"
                if m.texture:  # chemin souvent absolu (Windows) dans le .mtl : on garde le nom
                    nom_tex = Path(m.texture.replace("\\", "/")).name
                    source = par_nom.get(nom_tex.lower())
                    if source:
                        _extraire(z, source, sortie)
                        m.texture = Path(source).name
                    else:
                        m.texture = None
                nouvelles.append(Partie(f"p{i}", transformer(p.maillage, N), m))
            ecrire_obj(sortie / f"{fichier}.obj", nouvelles)

            dims = (maxi - mini) * k
            fiches.append({
                "id": f"{dossier_pack.name}/{fichier}",
                "nom": nom,
                "theme": theme,
                "triangles": int(triangles),
                "dimensions": [round(float(x), 3) for x in dims],
                "fichier": f"modeles/{dossier_pack.name}/{fichier}.obj",
            })
            noms_utilises.add(nom)
            vus[base] = vus.get(base, 0) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archives", type=Path, default=DOSSIER / "telechargements",
                        help="dossier des archives .zip (téléchargées si absentes)")
    args = parser.parse_args()

    if (DOSSIER / "modeles").exists():
        shutil.rmtree(DOSSIER / "modeles")
    fiches, vus = [], {}
    for dossier, archive, theme, page in PACKS:
        print(f"{dossier} ({BASE.replace('sites/default/files/', 'content/')}{page})")
        chemin = telecharger(archive, args.archives)
        avant = len(fiches)
        importer_pack(Path(dossier), chemin, theme, fiches, vus)
        print(f"  {len(fiches) - avant} modèles")

    index = {"licence": "CC0 (Quaternius, via OpenGameArt)", "modele_plongement": None, "modeles": fiches}
    vecteurs = None
    modele = ollama.choisir(list(PLONGEMENTS))
    if modele:
        print(f"plongements de {len(fiches)} fiches par {modele}…")
        textes = [PLONGEMENTS[modele][1] + texte_fiche(f) for f in fiches]
        vecteurs = np.concatenate([np.array(ollama.incorporer(modele, textes[i:i + 64]), np.float32)
                                   for i in range(0, len(textes), 64)])
        index["modele_plongement"] = modele
    else:
        print("pas de modèle de plongements dans Ollama : recherche par mots seulement "
              "(ollama pull embeddinggemma, puis relancer)")
    (DOSSIER / "index.json").write_text(json.dumps(index, indent=1, ensure_ascii=False) + "\n")
    if vecteurs is not None:
        np.save(DOSSIER / "vecteurs.npy", vecteurs)
    elif (DOSSIER / "vecteurs.npy").exists():
        (DOSSIER / "vecteurs.npy").unlink()
    print(f"{len(fiches)} modèles dans {DOSSIER}")
    Bibliotheque(DOSSIER)  # vérifie que tout se relit


if __name__ == "__main__":
    main()
