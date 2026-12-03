"""Étape 2 de la génération : un modèle de langage compose un objet 3D très simple.

À partir de la description courte (étape 1), le modèle répond par un assemblage de formes
simples (pavés, sphères, cylindres, cônes), chacune avec sa position, sa taille, sa rotation
et sa couleur, au format JSON imposé par SCHEMA. Il ne produit aucune géométrie lui-même :
c'est notre code (construction.py, avec scene/primitives.py) qui fabrique les maillages.

Le modèle peut se tromper (valeurs absurdes, forme inconnue, objet vide) : valider() remet
toute réponse dans les bornes, et VINYLE sert d'objet de repli si rien n'est exploitable.
"""

import re

import numpy as np

from pochettes_ar.generation import ollama

MODELES_TEXTE = ["qwen3:8b", "qwen2.5:7b", "llama3.1:8b"]

FORMES = ("boite", "sphere", "cylindre", "cone")
MODELE = "modele"  # pièce prise dans la bibliothèque de modèles existants (bibliotheque.py)
ANIMATIONS = ("tourne", "flotte", "balance", "rebondit", "aucune")
AXES = ("aucun", "x", "y", "z")
MAX_PIECES = 16

# La partie qui change (description, couleurs) est à la fin : Ollama garde en mémoire le
# début d'une consigne déjà lue (cache des clés et valeurs de l'attention), et ne relit donc
# que la fin pour les pochettes suivantes (~1 s au lieu de ~18 s pour 2000 tokens).
CONSIGNE = """Tu construis un petit objet 3D de style jouet, très simplifié, qui représente
le sujet donné à la fin.

Procède en deux temps :
1. "plan" : liste en quelques mots les parties reconnaissables du sujet (3 à 12), comme le
   ferait un enfant avec des jouets en bois. Un personnage = corps, tête, bras, jambes ; un
   véhicule = caisse, cabine, roues ; un instrument = caisse, manche…
2. "pieces" : une forme simple par partie du plan, placée et dimensionnée pour que
   l'ensemble ressemble au sujet. Les pièces doivent se toucher, l'objet est posé sur le sol.

Formes : "boite" (pavé), "sphere" (sphère ou ellipsoïde), "cylindre" (axe vertical y),
"cone" (axe vertical, pointe vers le haut). Pour coucher un cylindre ou un cône, tourne-le
de 90° autour de x (il pointe alors vers l'avant, z) ou de z (il pointe alors vers x).
Repère : y vers le haut, sol en y = 0 ; x vers la droite ; z vers l'avant (vers le
spectateur). L'objet tient dans un cube de 10 unités, centré en x = 0, z = 0.
Pour chaque pièce : "position" = centre [x, y, z] ; "taille" = [largeur x, hauteur y,
profondeur z] (diamètres pour une sphère ou un cylindre) ; "rotation" = degrés [autour de x,
autour de y, autour de z] ; "couleur" = "#rrggbb" ; "brillance" de 0 (mat) à 1 (métal) ;
"tourne_sur_soi" = "x", "y" ou "z" pour une roue, une hélice ou un disque qui tourne, sinon "aucun".
"animation" de l'objet entier : "tourne", "flotte", "balance", "rebondit" ou "aucune".

Exemple 1, « une voiture rouge » :
{{"nom": "voiture", "plan": ["caisse", "cabine", "4 roues"], "animation": "rebondit", "pieces": [
 {{"forme": "boite", "position": [0, 2, 0], "taille": [8, 2, 4], "rotation": [0, 0, 0], "couleur": "#d42a2a", "brillance": 0.6, "tourne_sur_soi": "aucun"}},
 {{"forme": "boite", "position": [-0.5, 3.8, 0], "taille": [4, 1.8, 3.6], "rotation": [0, 0, 0], "couleur": "#9fd3ff", "brillance": 0.9, "tourne_sur_soi": "aucun"}},
 {{"forme": "cylindre", "position": [2.6, 1.1, 2.1], "taille": [2.2, 0.8, 2.2], "rotation": [90, 0, 0], "couleur": "#1a1a1a", "brillance": 0.1, "tourne_sur_soi": "z"}},
 {{"forme": "cylindre", "position": [-2.6, 1.1, 2.1], "taille": [2.2, 0.8, 2.2], "rotation": [90, 0, 0], "couleur": "#1a1a1a", "brillance": 0.1, "tourne_sur_soi": "z"}},
 {{"forme": "cylindre", "position": [2.6, 1.1, -2.1], "taille": [2.2, 0.8, 2.2], "rotation": [90, 0, 0], "couleur": "#1a1a1a", "brillance": 0.1, "tourne_sur_soi": "z"}},
 {{"forme": "cylindre", "position": [-2.6, 1.1, -2.1], "taille": [2.2, 0.8, 2.2], "rotation": [90, 0, 0], "couleur": "#1a1a1a", "brillance": 0.1, "tourne_sur_soi": "z"}}]}}

Exemple 2, « un musicien qui marche » :
{{"nom": "musicien", "plan": ["jambes", "corps", "bras", "tête", "cheveux"], "animation": "balance", "pieces": [
 {{"forme": "cylindre", "position": [-0.6, 1.8, 0.4], "taille": [0.9, 3.6, 0.9], "rotation": [-15, 0, 0], "couleur": "#222233", "brillance": 0.2, "tourne_sur_soi": "aucun"}},
 {{"forme": "cylindre", "position": [0.6, 1.8, -0.4], "taille": [0.9, 3.6, 0.9], "rotation": [15, 0, 0], "couleur": "#222233", "brillance": 0.2, "tourne_sur_soi": "aucun"}},
 {{"forme": "boite", "position": [0, 5, 0], "taille": [2.6, 3.2, 1.4], "rotation": [0, 0, 0], "couleur": "#f0f0f0", "brillance": 0.2, "tourne_sur_soi": "aucun"}},
 {{"forme": "cylindre", "position": [-1.6, 5, 0], "taille": [0.7, 3, 0.7], "rotation": [0, 0, -10], "couleur": "#f0f0f0", "brillance": 0.2, "tourne_sur_soi": "aucun"}},
 {{"forme": "cylindre", "position": [1.6, 5, 0], "taille": [0.7, 3, 0.7], "rotation": [0, 0, 10], "couleur": "#f0f0f0", "brillance": 0.2, "tourne_sur_soi": "aucun"}},
 {{"forme": "sphere", "position": [0, 7.4, 0], "taille": [1.6, 1.8, 1.6], "rotation": [0, 0, 0], "couleur": "#f1c6a5", "brillance": 0.2, "tourne_sur_soi": "aucun"}},
 {{"forme": "sphere", "position": [0, 7.9, -0.2], "taille": [1.8, 1.2, 1.7], "rotation": [0, 0, 0], "couleur": "#5a3a1a", "brillance": 0.1, "tourne_sur_soi": "aucun"}}]}}

Exemple 3, « un bonhomme de neige » :
{{"nom": "bonhomme de neige", "plan": ["boule du bas", "tête", "nez", "chapeau"], "animation": "flotte", "pieces": [
 {{"forme": "sphere", "position": [0, 2, 0], "taille": [4, 4, 4], "rotation": [0, 0, 0], "couleur": "#f4f6ff", "brillance": 0.1, "tourne_sur_soi": "aucun"}},
 {{"forme": "sphere", "position": [0, 5, 0], "taille": [3, 3, 3], "rotation": [0, 0, 0], "couleur": "#f4f6ff", "brillance": 0.1, "tourne_sur_soi": "aucun"}},
 {{"forme": "cone", "position": [0, 5.2, 1.8], "taille": [0.5, 1.2, 0.5], "rotation": [90, 0, 0], "couleur": "#ff8a1f", "brillance": 0.2, "tourne_sur_soi": "aucun"}},
 {{"forme": "cylindre", "position": [0, 7.2, 0], "taille": [2, 1.6, 2], "rotation": [0, 0, 0], "couleur": "#202020", "brillance": 0.4, "tourne_sur_soi": "aucun"}}]}}

Ne recopie pas les exemples. Construis maintenant : « {description} »
Couleurs de la pochette, à utiliser si elles conviennent : {couleurs}."""

_PIECE = {
    "type": "object",
    "properties": {
        "forme": {"type": "string", "enum": list(FORMES)},
        "position": {"type": "array", "items": {"type": "number"}},
        "taille": {"type": "array", "items": {"type": "number"}},
        "rotation": {"type": "array", "items": {"type": "number"}},
        "couleur": {"type": "string"},
        "brillance": {"type": "number"},
        "tourne_sur_soi": {"type": "string", "enum": list(AXES)},
    },
    "required": ["forme", "position", "taille", "rotation", "couleur", "brillance", "tourne_sur_soi"],
}
SCHEMA = {
    "type": "object",
    "properties": {
        "nom": {"type": "string"},
        "plan": {"type": "array", "items": {"type": "string"}},
        "animation": {"type": "string", "enum": list(ANIMATIONS)},
        "pieces": {"type": "array", "items": _PIECE},
    },
    "required": ["nom", "plan", "animation", "pieces"],
}

# Objet de repli : un disque vinyle qui tourne sur sa platine (si l'IA est absente ou échoue).
VINYLE = {
    "nom": "disque vinyle",
    "animation": "aucune",
    "pieces": [
        {"forme": "boite", "position": [0, 0.5, 0], "taille": [10, 1, 8.5], "rotation": [0, 0, 0],
         "couleur": "#3a2a1e", "brillance": 0.3, "tourne_sur_soi": "aucun"},
        {"forme": "cylindre", "position": [-0.8, 1.15, 0], "taille": [7, 0.3, 7], "rotation": [0, 0, 0],
         "couleur": "#111111", "brillance": 0.8, "tourne_sur_soi": "y"},
        {"forme": "cylindre", "position": [-0.8, 1.35, 0], "taille": [2.4, 0.12, 2.4], "rotation": [0, 0, 0],
         "couleur": "#d8442c", "brillance": 0.2, "tourne_sur_soi": "y"},
        {"forme": "cylindre", "position": [3.8, 2.2, -3], "taille": [0.5, 2.4, 0.5], "rotation": [0, 0, 0],
         "couleur": "#c0c0c8", "brillance": 0.9, "tourne_sur_soi": "aucun"},
        {"forme": "boite", "position": [2.6, 3.3, -1.2], "taille": [0.3, 0.3, 4.4], "rotation": [0, -35, 0],
         "couleur": "#c0c0c8", "brillance": 0.9, "tourne_sur_soi": "aucun"},
    ],
}


def _nombres(valeurs, n, defaut, mini=-1e3, maxi=1e3):
    """Liste de n nombres finis dans [mini, maxi], complétée par défaut si la réponse est courte."""
    sortie = []
    for k in range(n):
        try:
            x = float(valeurs[k])
            x = x if x == x and abs(x) != float("inf") else defaut[k]  # NaN, infini -> défaut
        except (IndexError, TypeError, ValueError):
            x = defaut[k]
        sortie.append(min(max(x, mini), maxi))
    return sortie


def couleur_rgb(texte, defaut=(0.8, 0.8, 0.8)):
    """« #rrggbb » (ou « rrggbb », « #rgb ») -> (r, g, b) dans [0, 1]."""
    m = re.fullmatch(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})", str(texte).strip())
    if not m:
        return tuple(defaut)
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


def valider(composition):
    """Remet une composition dans les bornes ; lève ValueError si aucune pièce n'est utilisable."""
    if not isinstance(composition, dict):
        raise ValueError("la composition n'est pas un objet JSON")
    pieces = []
    for p in composition.get("pieces", [])[:MAX_PIECES]:
        if not isinstance(p, dict):
            continue
        forme = p.get("forme") if p.get("forme") in FORMES + (MODELE,) else "boite"
        modele = p.get("modele") if isinstance(p.get("modele"), str) else ""
        if forme == MODELE and not modele:
            forme = "boite"
        taille = _nombres(p.get("taille", []), 3, [1, 1, 1], mini=0.05, maxi=20)
        piece = {
            "forme": forme,
            "position": _nombres(p.get("position", []), 3, [0, 0, 0], mini=-20, maxi=20),
            "taille": taille,
            "rotation": _nombres(p.get("rotation", []), 3, [0, 0, 0], mini=-360, maxi=360),
            "couleur": p.get("couleur") if isinstance(p.get("couleur"), str) else "#cccccc",
            "brillance": _nombres([p.get("brillance")], 1, [0.3], mini=0, maxi=1)[0],
            "tourne_sur_soi": p.get("tourne_sur_soi") if p.get("tourne_sur_soi") in AXES else "aucun",
        }
        if forme == MODELE:
            piece["modele"] = modele[:120]
        pieces.append(piece)
    if not pieces:
        raise ValueError("aucune pièce utilisable")
    animation = composition.get("animation")
    plan = composition.get("plan", [])
    sortie = {
        "nom": str(composition.get("nom", "objet"))[:60],
        "plan": [str(x)[:60] for x in plan][:MAX_PIECES] if isinstance(plan, list) else [],
        "animation": animation if animation in ANIMATIONS else "tourne",
        "pieces": pieces,
    }
    for cle in ("mode", "modele", "date"):  # informations de suivi, gardées telles quelles
        if isinstance(composition.get(cle), str):
            sortie[cle] = composition[cle]
    return sortie


def composer(description, couleurs=(), modele=None, temperature=0.4, objets=()):
    """Composition validée de l'objet décrit. Lève OllamaIndisponible ou ValueError en cas d'échec."""
    modele = modele or ollama.choisir(MODELES_TEXTE)
    if modele is None:
        raise ollama.OllamaIndisponible(f"aucun modèle de texte installé parmi {MODELES_TEXTE}")
    consigne = CONSIGNE.format(description=description, couleurs=", ".join(couleurs) or "libres")
    composition = valider(ollama.discuter(modele, consigne, schema=SCHEMA, temperature=temperature))
    composition.update(modele=modele, mode="primitives")
    return composition


# --- Composition avec la bibliothèque de modèles existants ----------------------------------
#
# Deux appels au modèle de langage, avec une recherche entre les deux (« retrieval-augmented
# generation ») :
#   1. planifier : les parties du sujet, chacune avec des mots-clés en anglais ;
#   2. chercher  : pour le sujet entier et pour chaque partie, les modèles les plus proches
#                  dans la bibliothèque (bibliotheque.py) ;
#   3. composer  : l'IA place un modèle de la liste quand il correspond vraiment, et ne
#                  construit en formes simples que les pièces manquantes.

CONSIGNE_PLAN = """Tu prépares un petit objet 3D de style jouet qui représente le sujet donné
à la fin. Donne :
- "nom" : le nom de l'objet, en français, en quelques mots ;
- "sujet_anglais" : le sujet principal en 1 à 3 mots anglais (ex. "banana", "red sports car") ;
- "parties" : 1 à 4 objets DISTINCTS qui composent la scène (le sujet lui-même d'abord), chacun
  avec "partie" (français) et "anglais" (1 à 3 mots anglais, un nom d'objet entier qu'on
  pourrait trouver dans une collection de modèles 3D : "guitar", "palm tree", "crown",
  "woman"…). Des objets entiers, jamais leurs morceaux (pas "peel", "stem", "shadow").

Sujet : « {description} »"""

SCHEMA_PLAN = {
    "type": "object",
    "properties": {
        "nom": {"type": "string"},
        "sujet_anglais": {"type": "string"},
        "parties": {"type": "array", "items": {
            "type": "object",
            "properties": {"partie": {"type": "string"}, "anglais": {"type": "string"}},
            "required": ["partie", "anglais"]}, "maxItems": 4},
    },
    "required": ["nom", "sujet_anglais", "parties"],
}

CONSIGNE_BIBLIOTHEQUE = """Tu construis un petit objet 3D de style jouet qui représente le sujet
donné à la fin, en assemblant des pièces.

Deux sortes de pièces :
- "forme": "modele" : un modèle 3D déjà fait, pris dans la LISTE donnée à la fin (champ
  "modele" = son identifiant exact). Utilise-le seulement s'il représente vraiment la
  partie voulue (une banane pour une banane, pas un rocher pour une guitare). Le modèle
  garde ses proportions : il est agrandi pour tenir dans la boîte "taille". La liste dit ce
  qui a été cherché (« Pour … ») : refuse un modèle qui n'a que le nom en commun avec ce qui
  est cherché (un zèbre pour un passage piéton « zebra crossing »).
- "forme": "boite", "sphere", "cylindre" ou "cone" : une forme simple, pour les pièces
  qu'aucun modèle de la liste ne représente (champ "modele" = "").
Si un modèle de la liste représente le sujet entier, utilise-le, seul ou avec au plus 2 ou 3
formes simples pour d'AUTRES éléments distincts de la pochette (un soleil, un socle, un
nuage…). N'ajoute jamais de forme simple pour un morceau d'un modèle déjà placé (pas de tige
sur une banane, pas de roue sur une voiture) : le modèle est déjà complet. Au plus 8 pièces.
Pas de pièce pour le sol ou le décor (route, rue, passage piéton, eau, ciel, mur, fond) : la
pochette elle-même sert de sol. Les pièces ne se chevauchent pas : place-les côte à côte.
"taille" est en unités du cube de 10 (un personnage mesure environ 6 de haut), PAS les
proportions de la liste.

Formes simples : "boite" (pavé), "sphere", "cylindre" (axe vertical y), "cone" (axe
vertical, pointe vers le haut).
Repère : y vers le haut, sol en y = 0 ; x vers la droite ; z vers l'avant (vers le
spectateur), les modèles regardent vers +z. L'objet tient dans un cube de 10 unités,
centré en x = 0, z = 0. Pour chaque pièce : "position" = centre [x, y, z] ; "taille" =
[largeur x, hauteur y, profondeur z] (respecte les proportions l×h×p données dans la liste
pour un modèle) ; "rotation" = degrés [autour de x, autour de y, autour de z] ; "couleur" =
"#rrggbb" (utilisée pour les formes simples, et pour les modèles sans couleurs propres) ;
"brillance" de 0 (mat) à 1 (métal) ; "tourne_sur_soi" = "x", "y" ou "z" pour une pièce qui
tourne sur elle-même, sinon "aucun".
"animation" de l'objet entier : "tourne", "flotte", "balance", "rebondit" ou "aucune".

Exemple, « une banane sur une assiette », avec dans la liste "nourriture/banana"
(proportions 0.31 x 0.2 x 1) :
{{"nom": "banane sur assiette", "plan": ["banane", "assiette"], "animation": "tourne", "pieces": [
 {{"forme": "cylindre", "position": [0, 0.3, 0], "taille": [9, 0.6, 9], "rotation": [0, 0, 0], "couleur": "#f2f2f2", "brillance": 0.5, "tourne_sur_soi": "aucun", "modele": ""}},
 {{"forme": "modele", "position": [0, 1.6, 0], "taille": [2.5, 1.6, 8], "rotation": [0, 30, 0], "couleur": "#f5d000", "brillance": 0.2, "tourne_sur_soi": "aucun", "modele": "nourriture/banana"}}]}}

Sujet : « {description} »
Couleurs de la pochette, à utiliser si elles conviennent : {couleurs}.
Parties prévues : {parties}.
LISTE des modèles disponibles (identifiant : nom, proportions l x h x p) :
{liste}"""

SCHEMA_BIBLIOTHEQUE = {
    "type": "object",
    "properties": {
        "nom": {"type": "string"},
        "plan": {"type": "array", "items": {"type": "string"}},
        "animation": {"type": "string", "enum": list(ANIMATIONS)},
        "pieces": {"type": "array", "items": {
            "type": "object",
            "properties": {**_PIECE["properties"],
                           "forme": {"type": "string", "enum": list(FORMES) + [MODELE]},
                           "modele": {"type": "string"}},
            "required": _PIECE["required"] + ["modele"]}, "maxItems": 8},
    },
    "required": ["nom", "plan", "animation", "pieces"],
}

CANDIDATS_PAR_REQUETE = 3
MAX_CANDIDATS = 18


def planifier(description, modele):
    """Étape 1 : nom, sujet et parties, avec des mots-clés anglais pour la recherche."""
    plan = ollama.discuter(modele, CONSIGNE_PLAN.format(description=description), schema=SCHEMA_PLAN,
                           temperature=0.2)
    parties = [p for p in plan.get("parties", []) if isinstance(p, dict)][:8]
    return {
        "nom": str(plan.get("nom", ""))[:60],
        "sujet_anglais": str(plan.get("sujet_anglais", ""))[:60],
        "parties": [{"partie": str(p.get("partie", ""))[:40], "anglais": str(p.get("anglais", ""))[:40]}
                    for p in parties],
    }


def candidats(plan, bibliotheque):
    """Étape 2 : les modèles de la bibliothèque proches du sujet et de chaque partie.
    Renvoie [(requête, [fiches])], sans doublon, au plus MAX_CANDIDATS fiches en tout."""
    requetes = list(dict.fromkeys(r for r in [plan["sujet_anglais"]] + [p["anglais"] for p in plan["parties"]]
                                  if r.strip()))
    vus, groupes = set(), []
    for requete in requetes:
        fiches = [f for f in bibliotheque.chercher(requete, k=CANDIDATS_PAR_REQUETE) if f["id"] not in vus]
        fiches = fiches[:max(MAX_CANDIDATS - len(vus), 0)]
        vus.update(f["id"] for f in fiches)
        if fiches:
            groupes.append((requete, fiches))
    return groupes


def _liste(groupes):
    """Candidats regroupés par requête : l'IA voit ce qui a été cherché et ce qui a été trouvé
    (« zebra crossing » -> un zèbre : à refuser)."""
    lignes = []
    for requete, fiches in groupes:
        lignes.append(f"Pour « {requete} » :")
        for f in fiches:
            l, h, p = f["dimensions"]
            lignes.append(f'- "{f["id"]}" : {f["nom"]} ({f["theme"]}), proportions {l:.2g} x {h:.2g} x {p:.2g}')
    return "\n".join(lignes)


def composer_avec_bibliotheque(description, couleurs=(), bibliotheque=None, modele=None, temperature=0.4,
                               objets=()):
    """Composition qui pioche dans la bibliothèque ; sans bibliothèque (vide ou absente),
    revient à la composition en formes simples. Lève OllamaIndisponible ou ValueError.

    objets : objets visibles en anglais, donnés par l'IA de vision (description.py). Ils
    servent directement de requêtes, sans l'appel de planification (~10 s de gagnées)."""
    from pochettes_ar.generation.bibliotheque import Bibliotheque  # import tardif : fichiers lus à la demande

    bibliotheque = bibliotheque if bibliotheque is not None else Bibliotheque()
    if not len(bibliotheque):
        return composer(description, couleurs, modele, temperature)
    modele = modele or ollama.choisir(MODELES_TEXTE)
    if modele is None:
        raise ollama.OllamaIndisponible(f"aucun modèle de texte installé parmi {MODELES_TEXTE}")

    if objets:
        plan = {"nom": "", "sujet_anglais": objets[0],
                "parties": [{"partie": o, "anglais": o} for o in objets]}
    else:
        plan = planifier(description, modele)
    groupes = candidats(plan, bibliotheque)
    trouves = [f for _, fiches in groupes for f in fiches]
    if not trouves:
        # Rien d'approchant dans la bibliothèque : la composition d'origine, tout en formes
        # simples (sa consigne, avec plan et exemples, fait mieux dans ce cas).
        composition = composer(description, couleurs, modele, temperature)
        composition.update(recherche=plan, candidats=[])
        return composition
    parties = ", ".join(f"{p['partie']} ({p['anglais']})" for p in plan["parties"]) or "libres"
    consigne = CONSIGNE_BIBLIOTHEQUE.format(description=description, couleurs=", ".join(couleurs) or "libres",
                                            parties=parties, liste=_liste(groupes))
    composition = valider(ollama.discuter(modele, consigne, schema=SCHEMA_BIBLIOTHEQUE, temperature=temperature))

    # Un identifiant inventé, ou hors de la liste proposée, devient une boîte de même taille.
    permis = {f["id"] for f in trouves}
    for piece in composition["pieces"]:
        if piece["forme"] == MODELE and piece.get("modele") not in permis:
            piece["forme"] = "boite"
            piece.pop("modele", None)
    composition = arranger(composition, bibliotheque)
    composition.update(modele=modele, mode="bibliotheque", recherche=plan,
                       candidats=[f["id"] for f in trouves])
    return composition


# --- Arrangement : ce que le petit modèle de langage rate presque toujours ---------------------
# Mesuré sur les 5 albums de référence : il pose une dalle géante pour le sol (route, passage
# piéton) alors que la pochette EST le sol ; il recopie les proportions d'un modèle (0.32 x 1 x
# 0.18) comme taille, d'où des personnages minuscules à côté des formes simples ; il empile
# plusieurs modèles au même endroit. On corrige ces trois points par des règles simples.

TAILLE_MODELES = 6.0  # plus grand côté du plus grand modèle, dans le cube de 10 unités
ECART = 0.5  # entre deux modèles posés côte à côte


def _est_sol(piece):
    """Forme simple plate et très étendue : un sol, un fond, une route…"""
    l, h, p = piece["taille"]
    return piece["forme"] != MODELE and max(l, p) >= 5 and h <= 0.12 * max(l, p)


def arranger(composition, bibliotheque):
    """Retire les sols, met les modèles à une taille lisible et sépare ceux qui se chevauchent
    (posés au sol, en rang le long de x, dans l'ordre choisi par l'IA)."""
    pieces = [p for p in composition["pieces"] if not _est_sol(p)] or composition["pieces"]
    modeles = [p for p in pieces if p["forme"] == MODELE and p.get("modele") in bibliotheque.par_id]
    if modeles:
        # Taille réelle de chaque modèle : échelle uniforme s = min(taille / proportions)
        # (comme dans construction.py). Trop petits ? Toute la composition est agrandie d'un même
        # facteur (tailles et positions) : les formes simples gardent leur rapport aux modèles.
        dims = [np.array(bibliotheque.par_id[p["modele"]]["dimensions"], float) for p in modeles]
        reelles = [d * min(np.array(p["taille"]) / np.maximum(d, 1e-6)) for p, d in zip(modeles, dims)]
        plus_grand = max(float(r.max()) for r in reelles)
        if plus_grand < TAILLE_MODELES / 2:
            k = TAILLE_MODELES / max(plus_grand, 1e-6)
            reelles = [r * k for r in reelles]
            for p in pieces:
                p["taille"] = [round(float(v) * k, 3) for v in p["taille"]]
                p["position"] = [round(float(v) * k, 3) for v in p["position"]]
            for p, r in zip(modeles, reelles):
                p["taille"] = [round(float(v), 3) for v in r]
            # Une forme plate qui n'était pas un sol à l'échelle de l'IA peut le devenir.
            pieces = [p for p in pieces if p["forme"] == MODELE or not (
                max(p["taille"][0], p["taille"][2]) >= 0.8 * TAILLE_MODELES
                and p["taille"][1] <= 0.25 * max(p["taille"][0], p["taille"][2]))]
        # Chevauchement (au sol, dans le plan x-z) ? Alors on les pose en rang.
        def boite(p, r):
            return p["position"][0] - r[0] / 2, p["position"][0] + r[0] / 2, p["position"][2] - r[2] / 2, p["position"][2] + r[2] / 2

        def chevauchent(a, b):
            return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]

        boites = [boite(p, r) for p, r in zip(modeles, reelles)]
        if any(chevauchent(boites[i], boites[j]) for i in range(len(boites)) for j in range(i)):
            largeurs = [float(r[0]) for r in reelles]
            x = -(sum(largeurs) + ECART * (len(largeurs) - 1)) / 2
            for p, r, l in zip(modeles, reelles, largeurs):
                p["position"] = [round(x + l / 2, 3), round(float(r[1]) / 2, 3), 0.0]
                x += l + ECART
    composition["pieces"] = pieces
    return composition
