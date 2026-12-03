"""Bibliothèque de modèles 3D existants, dans laquelle l'IA pioche pour composer un objet.

Idée (« retrieval », comme Holodeck, CVPR 2024, qui pioche dans Objaverse) : plutôt que de
tout construire en formes simples, on cherche d'abord si un modèle déjà fait correspond à une
partie du sujet (« banana », « guitar », « fox »…), et on ne fabrique en primitives que les
pièces manquantes. Les modèles viennent de packs CC0 (outils/importer_bibliotheque.py), déjà
normalisés : centrés sur l'origine, plus grande dimension = 1.

Recherche :
- par le sens, si Ollama a un modèle de plongements (embeddinggemma, sinon nomic-embed-text) :
  chaque fiche (nom + thème) a un vecteur (bibliotheque/vecteurs.npy, calculé à l'import) ; la
  requête aussi ; on classe par cosinus. « puppy » trouve alors « pug », sans mot commun.
  Un seuil écarte les faux amis (mesuré sur des paires bonnes et mauvaises : avec
  embeddinggemma, ~0.58 en moyenne pour les bonnes, ~0.38 pour les mauvaises) ;
- sinon par les mots : nombre de mots communs entre la requête et le nom de la fiche.
Les requêtes sont en anglais (les noms des modèles le sont) : l'IA de vision donne les objets
visibles en anglais (description.py) ; à défaut, l'IA de texte les écrit (composition.planifier).

Le chargement des modèles passe par notre chargeur OBJ, et leur rendu par notre pipeline.
"""

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np

from pochettes_ar.generation import ollama
from pochettes_ar.scene.maillage import charger_obj

RACINE = Path(__file__).resolve().parent.parent.parent
# Modèles de plongements, par ordre de préférence : (préfixe des requêtes, préfixe des
# documents, seuil de cosinus). Ces modèles distinguent les documents indexés des requêtes
# par un préfixe, imposé par leur entraînement.
PLONGEMENTS = {
    "embeddinggemma": ("task: search result | query: ", "title: none | text: ", 0.48),
    "nomic-embed-text": ("search_query: ", "search_document: ", 0.62),
}

# Nombres et quantités : « four men » cherche « man ».
_QUANTITES = {"two", "three", "four", "five", "six", "several", "many", "some", "few", "group", "pair", "couple"}
_MOTS_VIDES = {"a", "an", "the", "of", "with", "and", "on", "in", "for", "to", "small", "big", "large"}


def texte_fiche(fiche):
    return f"{fiche['nom']}, {fiche['theme']}"


# Pluriels irréguliers anglais fréquents dans les descriptions de pochettes.
_IRREGULIERS = {"men": "man", "women": "woman", "people": "man", "persons": "man", "person": "man",
                "children": "child", "mice": "mouse", "geese": "goose", "teeth": "tooth", "feet": "foot",
                "knives": "knife", "leaves": "leaf", "wolves": "wolf", "loaves": "loaf"}


def singulier(mot):
    """Singulier approximatif d'un mot anglais (« trees » -> « tree », « men » -> « man »)."""
    if mot in _IRREGULIERS:
        return _IRREGULIERS[mot]
    if len(mot) > 4 and mot.endswith("ies"):
        return mot[:-3] + "y"  # berries -> berry
    if len(mot) > 4 and mot.endswith(("ches", "shes", "xes", "sses")):
        return mot[:-2]  # boxes -> box, glasses -> glass
    if len(mot) > 3 and mot.endswith("s") and not mot.endswith(("ss", "us", "is")):
        return mot[:-1]
    return mot


def normaliser_requete(requete):
    """Requête en minuscules, chaque mot au singulier. Les plongements rapprochent mal un
    pluriel de la fiche au singulier (« men » ne trouve pas « male standing », « man » oui) :
    l'IA de vision écrit parfois des pluriels malgré la consigne."""
    return " ".join(singulier(m) for m in re.findall(r"[a-z]+", requete.lower()) if m not in _QUANTITES)


def _mots(texte):
    """Mots en minuscules, au singulier approximatif, sans les mots vides."""
    return {singulier(m) for m in re.findall(r"[a-z]+", texte.lower()) if m not in _MOTS_VIDES}


class Bibliotheque:
    def __init__(self, dossier=RACINE / "bibliotheque"):
        self.dossier = Path(dossier)
        self.fiches, self.vecteurs, self.modele_plongement = [], None, None
        fichier = self.dossier / "index.json"
        if fichier.exists():
            index = json.loads(fichier.read_text())
            self.fiches = index["modeles"]
            self.modele_plongement = index.get("modele_plongement")
            if self.modele_plongement and (self.dossier / "vecteurs.npy").exists():
                v = np.load(self.dossier / "vecteurs.npy").astype(np.float64)
                if len(v) == len(self.fiches):
                    self.vecteurs = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
        self.par_id = {f["id"]: f for f in self.fiches}
        self._mots_fiches = [(_mots(f["nom"]), _mots(f["theme"])) for f in self.fiches]
        self._parties = {}  # id -> liste de Partie (chargée à la première demande)
        self._plongement_ok = None  # le modèle de plongements répond-il ? (testé une fois)

    def __len__(self):
        return len(self.fiches)

    # --- Recherche ----------------------------------------------------------------------------

    def _scores_mots(self, requete):
        q = _mots(requete)
        return np.array([2.0 * len(q & nom) + 0.5 * len(q & theme) for nom, theme in self._mots_fiches])

    def _scores_sens(self, requete):
        if self.vecteurs is None or self._plongement_ok is False:
            return None
        try:
            prefixe = PLONGEMENTS.get(self.modele_plongement, ("", "", 0.5))[0]
            v = np.array(ollama.incorporer(self.modele_plongement, [prefixe + requete], timeout=30)[0])
            self._plongement_ok = True
        except (ollama.OllamaIndisponible, KeyError, IndexError):
            self._plongement_ok = False  # pas de nouvel essai : on reste sur les mots
            return None
        return self.vecteurs @ (v / max(np.linalg.norm(v), 1e-12))

    def chercher(self, requete, k=5, seuil=None):
        """Les k fiches les plus proches de la requête (anglais), les meilleures d'abord.
        Par le sens : cosinus >= seuil (celui du modèle) ; par les mots : au moins un mot du
        nom en commun."""
        if seuil is None:
            seuil = PLONGEMENTS.get(self.modele_plongement, ("", "", 0.5))[2]
        requete = normaliser_requete(requete)
        if not self.fiches or not requete:
            return []
        mots = self._scores_mots(requete)
        sens = self._scores_sens(requete)
        if sens is not None:
            score = sens + 0.05 * mots  # à sens égal, un mot exact départage
            ok = sens >= seuil
        else:
            score, ok = mots, mots >= 2.0
        # Nom composé anglais : le mot principal est le dernier (« zebra crossing » est un
        # passage, « red sports car » une voiture). Une fiche qui partage un mot de la requête,
        # mais pas celui-là, est un faux ami : le zèbre pour le passage piéton.
        q = re.findall(r"[a-z]+", requete.lower())
        if len(q) >= 2:
            tete, autres = _mots(q[-1]), _mots(" ".join(q[:-1]))
            faux = np.array([bool(nom & autres) and not (nom & tete) for nom, _ in self._mots_fiches])
            ok = ok & ~faux
        ordre = [i for i in np.argsort(-score, kind="stable") if ok[i]][:k]
        return [self.fiches[i] for i in ordre]

    # --- Modèles ------------------------------------------------------------------------------

    def parties(self, id_modele):
        """Parties du modèle (copies : l'appelant peut les transformer et changer leur matériau).
        Les textures ont un chemin absolu, pour que l'objet composé les retrouve."""
        if id_modele not in self._parties:
            fiche = self.par_id[id_modele]
            chemin = self.dossier / fiche["fichier"]
            parties = charger_obj(chemin)
            for p in parties:
                if p.materiau.texture:
                    p.materiau.texture = str((chemin.parent / p.materiau.texture).resolve())
            self._parties[id_modele] = parties
        return [replace(p, materiau=replace(p.materiau)) for p in self._parties[id_modele]]
