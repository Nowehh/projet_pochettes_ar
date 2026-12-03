"""Génération d'un objet 3D pour une pochette inconnue, en arrière-plan, avec cache sur disque.

    pochette redressée
      -> 1. description (modèle de vision)           : « un prisme qui décompose la lumière »
      -> 2. identification de l'album (texte lu, ou album reconnu par l'IA, vérifié avec
            MusicBrainz et la pochette officielle ; voir identification.py)
      -> 3. composition (modèle de langage)          : pièces simples en JSON
      -> 4. construction (notre code)                : maillage, puis rendu par notre pipeline

Les étapes 1 et 3 prennent plusieurs secondes : elles tournent dans un fil d'exécution à part,
pour que la boucle webcam continue (la pochette est suivie et affiche « génération en cours »
pendant ce temps). Une seule génération à la fois : le Mac n'a qu'un GPU à partager.

Si l'IA est absente ou échoue, l'objet de repli (platine vinyle) est utilisé.

Cache : cache/pochettes/<id>/reference.jpg (image redressée, la référence ORB),
pochette.json (titre, description, compositions) et objet.obj (l'objet choisi, en OBJ
standard). Au lancement suivant, la pochette est reconnue directement et son objet
reconstruit sans appeler l'IA.

Versions : un objet qui ne convient pas se régénère (regenerer : seule l'étape 3 est
refaite, avec plus de hasard, à partir de la description déjà connue) ; chaque composition
est gardée dans pochette.json (« versions »), et on passe de l'une à l'autre sans IA
(changer_version). La version choisie est enregistrée : c'est elle qui revient au lancement.

Deux modes de composition, au choix (attribut mode) :
- "bibliotheque" : l'IA pioche dans des modèles 3D existants (bibliotheque.py) et ne
  construit en formes simples que les pièces manquantes ;
- "primitives"   : l'IA construit tout en formes simples (le mode d'origine).
"""

import json
import queue
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from pochettes_ar.generation import composition as compo
from pochettes_ar.generation.construction import construire_parties
from pochettes_ar.generation.description import decrire
from pochettes_ar.generation.identification import identifier
from pochettes_ar.generation.ollama import OllamaIndisponible
from pochettes_ar.rendu.objet import ObjetRendu
from pochettes_ar.scene.maillage import ecrire_obj

MODES = ("bibliotheque", "primitives")
TEMPERATURE_REGENERATION = 0.9  # plus de hasard qu'à la première génération (0.4)


@dataclass
class Resultat:
    id: str
    titre: str
    infos: dict  # contenu de pochette.json
    objet: object = None  # ObjetRendu
    entree: dict = field(default_factory=dict)  # entrée d'animation
    erreur: str = ""  # message si l'IA a échoué (objet de repli)
    regeneration: bool = False  # nouvelle version d'une pochette déjà connue

    @property
    def titre_affiche(self):
        """Titre, suivi de la version choisie s'il y en a plusieurs : « Album [v2/3] »."""
        versions = self.infos.get("versions", [])
        if len(versions) > 1:
            return f"{self.titre} [v{self.infos.get('version', 0) + 1}/{len(versions)}]"
        return self.titre


def generer(image_bgr, decrire_=decrire, composer_=compo.composer, identifier_=identifier):
    """Pipeline complet, synchrone. Renvoie (infos, erreur) ; ne lève pas d'exception."""
    infos = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "titre": "Pochette inconnue"}
    try:
        d = decrire_(image_bgr)
        infos.update(artiste=d.artiste, album=d.album, description=d.description,
                     couleurs=d.couleurs, modele_vision=d.modele, titre=d.titre)
        infos.update(reconnu_artiste=d.reconnu_artiste, reconnu_album=d.reconnu_album)
        identite = identifier_(d, image_bgr)
        if identite:
            infos.update(artiste=identite.artiste, album=identite.album, titre=identite.titre,
                         musicbrainz_release_group=identite.mbid, identification=identite.methode)
        infos["objets"] = d.objets
        infos["composition"] = composer_(d.description, d.couleurs, objets=d.objets)
        return infos, ""
    except (OllamaIndisponible, ValueError, KeyError, TypeError) as erreur:
        infos["composition"] = compo.VINYLE
        return infos, f"{type(erreur).__name__} : {erreur}"


def versions(infos):
    """Liste des compositions de la pochette et indice de la version choisie (anciens
    pochette.json, sans « versions » : une seule version, la composition)."""
    liste = infos.get("versions") or [infos["composition"]]
    return liste, min(max(int(infos.get("version", len(liste) - 1)), 0), len(liste) - 1)


def _resultat(id_pochette, infos, erreur="", dossier=None, regeneration=False):
    """Construit l'objet de la composition choisie ; avec dossier, l'écrit aussi en OBJ."""
    parties, entree = construire_parties(compo.valider(infos["composition"]))
    if dossier is not None:
        ecrire_obj(Path(dossier) / "objet.obj", parties)
    return Resultat(id_pochette, infos.get("titre", "Pochette inconnue"), infos,
                    ObjetRendu.depuis_parties(parties), entree, erreur, regeneration)


class Generateur:
    def __init__(self, dossier_cache, generer_=None, mode=None, composeurs=None):
        """generer_ : remplace tout le pipeline (tests) ; composeurs : {mode: fonction
        (description, couleurs, temperature) -> composition}, pour remplacer l'IA (tests)."""
        self.dossier = Path(dossier_cache) / "pochettes"
        self._generer = generer_
        self._composeurs = composeurs or {
            "bibliotheque": lambda d, c, temperature=0.4, objets=(): compo.composer_avec_bibliotheque(
                d, c, temperature=temperature, objets=objets),
            "primitives": lambda d, c, temperature=0.4, objets=(): compo.composer(d, c, temperature=temperature),
        }
        if mode is None:
            from pochettes_ar.generation.construction import bibliotheque_par_defaut

            mode = "bibliotheque" if len(bibliotheque_par_defaut()) else "primitives"
        self.mode = mode
        self._executeur = ThreadPoolExecutor(max_workers=1, thread_name_prefix="generation")
        self._termines = queue.Queue()
        self.en_cours = set()

    def changer_mode(self):
        self.mode = MODES[(MODES.index(self.mode) + 1) % len(MODES)]
        return self.mode

    def _composer(self, description, couleurs, temperature=0.4, objets=()):
        composition = self._composeurs[self.mode](description, couleurs, temperature=temperature, objets=objets)
        composition.setdefault("mode", self.mode)
        composition["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
        return composition

    def _ecrire(self, id_pochette, infos):
        dossier = self.dossier / id_pochette
        dossier.mkdir(parents=True, exist_ok=True)
        (dossier / "pochette.json").write_text(json.dumps(infos, indent=2, ensure_ascii=False) + "\n")
        return dossier

    def lire(self, id_pochette):
        """Contenu de pochette.json, ou None si la pochette n'a pas (encore) été générée."""
        fichier = self.dossier / id_pochette / "pochette.json"
        return json.loads(fichier.read_text()) if fichier.exists() else None

    def nouvel_id(self):
        return time.strftime("pochette_%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"

    def lancer(self, id_pochette, image_redressee):
        """Démarre la génération en arrière-plan ; le résultat arrivera par termines()."""
        self.en_cours.add(id_pochette)
        dossier = self.dossier / id_pochette
        dossier.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dossier / "reference.jpg"), image_redressee)

        def travail():
            try:
                if self._generer is not None:
                    infos, erreur = self._generer(image_redressee)
                else:
                    infos, erreur = generer(image_redressee, composer_=self._composer)
                if erreur:
                    infos["erreur"] = erreur
                infos["versions"], infos["version"] = [infos["composition"]], 0
                self._ecrire(id_pochette, infos)
                self._termines.put(_resultat(id_pochette, infos, erreur, dossier))
            except Exception as erreur:  # dernier filet : la boucle webcam ne doit jamais attendre
                infos = {"titre": "Pochette inconnue", "composition": compo.VINYLE, "erreur": repr(erreur)}
                self._termines.put(_resultat(id_pochette, infos, repr(erreur)))

        self._executeur.submit(travail)

    def regenerer(self, id_pochette):
        """Nouvelle composition pour une pochette déjà générée, en arrière-plan. Elle s'ajoute
        aux versions et devient la version choisie. Renvoie False si c'est impossible
        (pochette inconnue du cache, ou génération déjà en cours)."""
        infos = self.lire(id_pochette)
        if infos is None or id_pochette in self.en_cours:
            return False
        if not infos.get("description"):  # la description avait échoué : tout refaire
            image = cv2.imread(str(self.dossier / id_pochette / "reference.jpg"))
            if image is None:
                return False
            self.lancer(id_pochette, image)
            return True
        self.en_cours.add(id_pochette)

        def travail():
            try:
                composition = self._composer(infos["description"], infos.get("couleurs", []),
                                             temperature=TEMPERATURE_REGENERATION, objets=infos.get("objets", []))
                liste, _ = versions(infos)
                infos["versions"] = liste + [composition]
                infos["version"] = len(infos["versions"]) - 1
                infos["composition"] = composition
                infos.pop("erreur", None)
                dossier = self._ecrire(id_pochette, infos)
                self._termines.put(_resultat(id_pochette, infos, "", dossier, regeneration=True))
            except Exception as erreur:  # l'ancienne version reste affichée
                self._termines.put(_resultat(id_pochette, infos, repr(erreur), regeneration=True))

        self._executeur.submit(travail)
        return True

    def changer_version(self, id_pochette, pas=1):
        """Passe à la version suivante (pas = 1) ou précédente (-1), sans IA ; le choix est
        enregistré. Renvoie le Resultat, ou None s'il n'y a qu'une version."""
        infos = self.lire(id_pochette)
        if infos is None or id_pochette in self.en_cours:
            return None
        liste, choisie = versions(infos)
        if len(liste) < 2:
            return None
        infos["versions"], infos["version"] = liste, (choisie + pas) % len(liste)
        infos["composition"] = liste[infos["version"]]
        return _resultat(id_pochette, infos, "", self._ecrire(id_pochette, infos))

    def termines(self):
        """Résultats arrivés depuis le dernier appel (à appeler à chaque image, sans attendre)."""
        resultats = []
        while True:
            try:
                r = self._termines.get_nowait()
            except queue.Empty:
                return resultats
            self.en_cours.discard(r.id)
            resultats.append(r)

    def charger_cache(self):
        """Pochettes générées lors des lancements précédents : [(Resultat, image de référence)]."""
        trouves = []
        for dossier in sorted(self.dossier.glob("*/")) if self.dossier.exists() else []:
            fichier, image = dossier / "pochette.json", cv2.imread(str(dossier / "reference.jpg"))
            if not fichier.exists() or image is None:
                continue  # génération interrompue avant la fin
            try:
                infos = json.loads(fichier.read_text())
                liste, choisie = versions(infos)
                infos["composition"] = liste[choisie]
                trouves.append((_resultat(dossier.name, infos), image))
            except (ValueError, KeyError) as erreur:
                print(f"cache illisible, ignoré : {dossier} ({erreur})")
        return trouves

    def arreter(self):
        self._executeur.shutdown(wait=False, cancel_futures=True)
