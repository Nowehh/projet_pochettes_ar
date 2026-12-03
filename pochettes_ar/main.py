"""Point d'entrée : boucle capture -> reconnaissance -> pose -> rendu -> affichage.

Pour chaque pochette reconnue : pose (solvePnP), lissée dans le temps (vision/lissage.py),
puis rendu de son modèle 3D animé (scene/animations.py) par notre pipeline
(pochettes_ar/rendu/), composé par-dessus l'image webcam.

Pochettes inconnues (vision/decouverte.py, pochettes_ar/generation/) : un grand
quadrilatère stable qui n'est pas une pochette connue est redressé et devient une nouvelle
référence ; en arrière-plan, une IA locale (Ollama) le décrit en quelques mots puis compose
un objet 3D simple, que notre code construit. La pochette est suivie pendant la génération.

Lancement :
    uv run python -m pochettes_ar.main                  # webcam 0
    uv run python -m pochettes_ar.main --camera 1
    uv run python -m pochettes_ar.main --image photo.jpg   # sur une photo
Touches : q ou Échap pour quitter ; i : statistiques ; a : axes X, Y, Z ; c : contour et titre ;
m : modèle 3D (affiché / masqué) ; l : lissage de la pose ; p : pause de l'animation ;
g : modèles générés par IA (cache/) ou modèles classiques (modeles/) ;
d : découverte automatique des pochettes inconnues ; n : capturer la pochette du cadre guide ;
o : ombres portées (cartes d'ombre) ou rendu d'origine ;
r : régénérer l'objet de la pochette découverte visible (nouvelle version) ;
v : version suivante de son objet (le choix est enregistré) ;
b : composition des prochains objets avec la bibliothèque de modèles, ou en formes simples.
"""

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2

from pochettes_ar.generation import ollama
from pochettes_ar.generation.composition import MODELES_TEXTE
from pochettes_ar.generation.description import MODELES_VISION
from pochettes_ar.generation.generateur import Generateur
from pochettes_ar.rendu.pipeline import Appel, Pipeline
from pochettes_ar.scene.animations import animer
from pochettes_ar.scene.catalogue import Catalogue
from pochettes_ar.vision import calibration
from pochettes_ar.vision.affichage import (dessiner_axes, dessiner_candidat, dessiner_detection,
                                           dessiner_guide, dessiner_infos)
from pochettes_ar.vision.capture import ouvrir_camera
from pochettes_ar.vision.decouverte import Decouvreur, cadre_guide, redresser, trouver_quadrilatere
from pochettes_ar.vision.lissage import LisseurPoses
from pochettes_ar.vision.pose import estimer_pose
from pochettes_ar.vision.reconnaissance import Reconnaisseur

RACINE = Path(__file__).resolve().parent.parent
FENETRE = "Pochettes AR"
TITRE_EN_COURS = "Nouvelle pochette (generation en cours...)"


class Application:
    def __init__(self):
        self.reconnaisseur = Reconnaisseur(RACINE / "albums")
        self.catalogue = Catalogue(RACINE / "modeles", RACINE / "cache")
        self.lisseur = LisseurPoses()
        self.decouvreur = Decouvreur()
        self.generateur = Generateur(RACINE / "cache")
        self.calib = self.pipeline = None
        self.options = {"infos": True, "axes": False, "contour": True, "modele": True,
                        "lissage": True, "pause": False, "decouverte": True, "ombres": True}
        self.horloge = time.perf_counter()  # instant réel de la dernière image
        self.t_animation = 0.0  # temps de l'animation (s'arrête en pause)
        self.candidat = None  # quadrilatère inconnu en cours d'observation (affichage)
        self.visible = None  # pochette découverte visible à l'image précédente (touches r, v)

        # Albums de référence (albums/) : leur objet est composé par l'IA comme pour une pochette
        # découverte (régénérable, avec versions) ; le modèle fait main reste derrière la touche g.
        self.albums = {r.id: r.titre for r in self.reconnaisseur.references}
        self.fichiers_albums = {k: v["fichier"] for k, v in
                                json.loads((RACINE / "albums" / "albums.json").read_text()).items()}
        self.echecs = set()  # albums dont la génération a échoué (IA absente) : pas de nouvel essai

        # Objets générés lors des lancements précédents : reconnus et animés sans IA.
        for resultat, reference in self.generateur.charger_cache():
            if resultat.id in self.albums:  # déjà indexé depuis albums/
                self._titre_album(resultat)
                self.reconnaisseur.renommer(resultat.id, resultat.titre_affiche)
                self.catalogue.ajouter_genere(resultat.id, resultat.objet, resultat.entree)
            elif self.reconnaisseur.ajouter_reference(resultat.id, resultat.titre_affiche, reference):
                self.catalogue.ajouter_genere(resultat.id, resultat.objet, resultat.entree)

    def _titre_album(self, resultat):
        """Un album de référence garde son titre (albums.json), même si l'IA ne l'a pas identifié."""
        if resultat.id in self.albums:
            resultat.titre = self.albums[resultat.id]

    # --- Pochettes inconnues -----------------------------------------------------------------

    def acquerir(self, image, coins, instant=0.0):
        """Redresse la pochette délimitée par coins et lance la génération de son objet.
        Renvoie l'identifiant de la nouvelle pochette, ou None si elle est refusée."""
        self.decouvreur.attendre(instant)
        pochette = redresser(image, coins)
        if self.reconnaisseur.reconnaitre(pochette):
            return None  # c'est une pochette déjà connue, vue de trop près ou de biais
        id_pochette = self.generateur.nouvel_id()
        if not self.reconnaisseur.ajouter_reference(id_pochette, TITRE_EN_COURS, pochette):
            print("pochette refusée : pas assez de texture pour la suivre (ORB)")
            return None
        self.generateur.lancer(id_pochette, pochette)
        print(f"nouvelle pochette {id_pochette} : génération de son objet en arrière-plan")
        return id_pochette

    def generer_album(self, id_album):
        """Première génération de l'objet d'un album de référence, depuis son image de albums/."""
        image = cv2.imread(str(RACINE / "albums" / self.fichiers_albums[id_album]))
        if image is None or self.generateur.en_cours:
            return False
        self.generateur.lancer(id_album, cv2.resize(image, (600, 600), interpolation=cv2.INTER_AREA))
        self.reconnaisseur.renommer(id_album, f"{self.albums[id_album]} (generation en cours...)")
        print(f"{self.albums[id_album]} : composition de son objet par l'IA ({self.generateur.mode})")
        return True

    def regenerer(self):
        """Touche r : nouvelle version de l'objet de la pochette visible (découverte, ou album de
        référence)."""
        if self.visible is None:
            print("régénération : aucune pochette à l'image")
        elif self.visible in self.albums and self.generateur.lire(self.visible) is None:
            self.echecs.discard(self.visible)
            if not self.generer_album(self.visible):
                print("régénération impossible : génération déjà en cours")
        elif self.generateur.regenerer(self.visible):
            infos = self.generateur.lire(self.visible) or {}
            titre = self.albums.get(self.visible, infos.get("titre", "Pochette"))
            self.reconnaisseur.renommer(self.visible, f"{titre} (nouvelle version...)")
            print(f"{self.visible} : nouvelle version en cours ({self.generateur.mode})")
        else:
            print("régénération impossible : génération déjà en cours")

    def changer_version(self, pas=1):
        """Touche v : version suivante de l'objet de la pochette découverte visible."""
        r = self.generateur.changer_version(self.visible, pas) if self.visible else None
        if r is None:
            print("une seule version pour cette pochette (touche r pour en générer une autre)")
            return
        self._titre_album(r)
        self.reconnaisseur.renommer(r.id, r.titre_affiche)
        self.catalogue.ajouter_genere(r.id, r.objet, r.entree)
        print(f"{r.id} : {r.titre_affiche} -> {r.infos['composition']['nom']}")

    def _recevoir_generations(self):
        for r in self.generateur.termines():
            self._titre_album(r)
            self.reconnaisseur.renommer(r.id, r.titre_affiche)
            if r.id in self.albums and r.erreur and not r.regeneration:
                # IA absente : l'album garde son modèle fait main, et rien n'est mis en cache.
                self.echecs.add(r.id)
                shutil.rmtree(self.generateur.dossier / r.id, ignore_errors=True)
                print(f"{r.id} : IA indisponible ({r.erreur}), le modèle fait main reste")
                continue
            if r.regeneration and r.erreur:
                print(f"{r.id} : régénération en échec ({r.erreur}), l'ancienne version reste")
                continue
            self.catalogue.ajouter_genere(r.id, r.objet, r.entree)
            if r.erreur:
                print(f"{r.id} : IA indisponible ou en échec ({r.erreur}) -> objet de repli")
            else:
                print(f"{r.id} : {r.titre} -> « {r.infos.get('description')} » -> "
                      f"{r.infos['composition']['nom']} ({len(r.infos['composition']['pieces'])} pièces)")

    # --- Clavier ------------------------------------------------------------------------------

    def touche(self, touche, brute, instant):
        """Réagit à une touche ; renvoie False pour quitter. brute : image sans annotations."""
        if touche in (ord("q"), 27):
            return False
        if touche == ord("g"):
            etat = self.catalogue.changer_etat()
            print("5 albums de référence :", {"composé": "objets composés par l'IA (comme les autres)",
                                              "IA": "modèles TripoSR (cache/)",
                                              "classique": "modèles faits main"}[etat])
        elif touche == ord("r"):
            self.regenerer()
        elif touche == ord("v"):
            self.changer_version()
        elif touche == ord("b"):
            print("composition des prochains objets :", self.generateur.changer_mode())
        elif touche == ord("n"):
            if self.acquerir(brute, cadre_guide(brute.shape), instant) is None:
                print("capture refusée : pochette déjà connue, ou pas assez de texture")
        for lettre, option in (("i", "infos"), ("a", "axes"), ("c", "contour"), ("m", "modele"),
                               ("l", "lissage"), ("p", "pause"), ("d", "decouverte"), ("o", "ombres")):
            if touche == ord(lettre):
                self.options[option] = not self.options[option]
        return True

    # --- Une image ------------------------------------------------------------------------------

    def traiter(self, image, ips=0.0):
        maintenant = time.perf_counter()
        if not self.options["pause"]:
            self.t_animation += maintenant - self.horloge
        self.horloge = maintenant

        if self.pipeline is None:  # la résolution réelle n'est connue qu'à la première image
            self.calib = calibration.charger(image.shape[1], image.shape[0])
            self.pipeline = Pipeline(image.shape[1], image.shape[0], self.calib.K)

        self._recevoir_generations()
        detections = self.reconnaisseur.reconnaitre(image)
        self.visible = next((d.id for d in detections if self.catalogue.source(d.id) == "composé"
                             or d.id in self.generateur.en_cours or d.id in self.albums), None)
        # Album de référence vu pour la première fois sans objet composé : on le compose (une
        # fois ; l'ancien modèle reste affiché pendant ce temps).
        for d in detections:
            if (d.id in self.albums and d.id not in self.catalogue.generes and d.id not in self.echecs
                    and self.catalogue.composes and self.generateur.lire(d.id) is None):
                self.generer_album(d.id)
        poses = [estimer_pose(d, self.calib) for d in detections]
        if self.options["lissage"]:
            poses = [self.lisseur.lisser(d.id, pose, maintenant) if pose is not None else None
                     for d, pose in zip(detections, poses)]

        # Découverte : un quadrilatère inconnu resté stable est acquis.
        self.candidat = None
        if self.options["decouverte"]:
            coins = self.decouvreur.mettre_a_jour(image, detections, maintenant)
            if coins is not None:
                self.acquerir(image, coins, maintenant)
            self.candidat = self.decouvreur.candidat

        # Rendu 3D : un appel de dessin par pochette reconnue qui a une pose et un modèle.
        if self.options["modele"]:
            appels = []
            for d, pose in zip(detections, poses):
                objet = self.catalogue.objet(d.id)
                if pose is not None and objet is not None:
                    etat = animer(self.catalogue.entree(d.id), objet, self.t_animation)
                    appels.append(Appel(objet, pose.matrice(), **etat))
            self.pipeline.ombres = self.options["ombres"]
            image = self.pipeline.rendre(image, appels)

        # Annotations 2D de contrôle, par-dessus le rendu.
        for detection, pose in zip(detections, poses):
            if self.options["contour"]:
                dessiner_detection(image, detection, pose)
            if self.options["axes"] and pose is not None:
                dessiner_axes(image, pose, self.calib.K)
        if self.candidat is not None:
            dessiner_candidat(image, self.candidat, self.decouvreur.progression)
        elif not detections:
            dessiner_guide(image, cadre_guide(image.shape))
        if self.options["infos"]:
            reglages = (f"ombres : {'oui' if self.options['ombres'] else 'non'} (o)   "
                        f"composition : {self.generateur.mode} (b)   r : regenerer   v : version")
            dessiner_infos(image, self.reconnaisseur.stats, ips, self.calib,
                           self.pipeline.stats if self.options["modele"] else None, reglages)
        return image


def main():
    parser = argparse.ArgumentParser(description="Reconnaissance de pochettes d'album")
    parser.add_argument("--camera", type=int, default=0, help="indice de la webcam")
    parser.add_argument("--image", help="analyser une image fixe au lieu de la webcam")
    args = parser.parse_args()

    app = Application()
    print(f"{len(app.reconnaisseur.references)} pochettes indexées : "
          + ", ".join(f"{r.titre} ({app.catalogue.source(r.id)})" for r in app.reconnaisseur.references))
    installes = ollama.modeles_installes()
    vision, texte = ollama.choisir(MODELES_VISION, installes), ollama.choisir(MODELES_TEXTE, installes)
    if vision and texte:
        print(f"IA locale (Ollama) : description par {vision}, composition par {texte}")
    else:
        print("IA locale indisponible (Ollama arrêté ou modèles absents) : "
              "les pochettes inconnues recevront l'objet de repli (platine vinyle)")
    from pochettes_ar.generation.construction import bibliotheque_par_defaut

    taille = len(bibliotheque_par_defaut())
    print(f"bibliothèque de modèles : {taille} modèles ; composition des objets : {app.generateur.mode} (touche b)"
          if taille else "bibliothèque de modèles absente (uv run python -m outils.importer_bibliotheque) : "
                         "objets en formes simples")

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise SystemExit(f"image illisible : {args.image}")
        # Photo fixe : pas d'attente de stabilité, une pochette inconnue est acquise tout de suite.
        if not app.reconnaisseur.reconnaitre(image):
            coins = trouver_quadrilatere(image)
            app.acquerir(image, coins if coins is not None else cadre_guide(image.shape))
        app.options["decouverte"] = False
        try:
            while True:
                cv2.imshow(FENETRE, app.traiter(image.copy()))
                if not app.touche(cv2.waitKey(30) & 0xFF, image, time.perf_counter()):
                    break
        finally:
            app.generateur.arreter()
            cv2.destroyAllWindows()
        return

    camera = ouvrir_camera(args.camera)
    ips, precedent = 0.0, time.perf_counter()
    try:
        while True:
            ok, image = camera.read()
            if not ok:
                break
            brute = image.copy()  # avant les annotations, pour une capture propre (touche n)
            cv2.imshow(FENETRE, app.traiter(image, ips))

            maintenant = time.perf_counter()
            ips = 0.9 * ips + 0.1 / max(maintenant - precedent, 1e-6)  # moyenne glissante
            precedent = maintenant

            if not app.touche(cv2.waitKey(1) & 0xFF, brute, maintenant):
                break
    finally:
        camera.release()
        app.generateur.arreter()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
