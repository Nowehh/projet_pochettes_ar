"""Ombres portées par carte d'ombre (« shadow map », M&S ch. 11, applications du placage de
texture ; Williams 1978), avec filtrage PCF (« percentage-closer filtering », Reeves 1987).

Idée : un point est à l'ombre s'il est caché de la lumière par un autre objet. C'est une
question de visibilité, comme celle que règle le z-buffer, mais vue depuis la lumière :
    1. passe de la lumière : on rasterise l'objet avec NOTRE rasteriseur, dans un z-buffer
       placé « à la place » de la lumière. On obtient, pour chaque direction de la lumière,
       la profondeur de la surface la plus proche d'elle : c'est la carte d'ombre, une
       texture de profondeurs ;
    2. passe de la caméra : pour chaque pixel éclairé (objet, ou pochette sous l'objet), on
       projette son point 3D dans la carte, comme on lirait une texture, et on compare sa
       profondeur à celle de la carte. Plus loin de la lumière que la surface enregistrée :
       quelque chose est entre lui et la lumière, il est à l'ombre.

La lumière du projet est directionnelle (une lampe lointaine, fixée à la pochette) : la
passe de la lumière utilise donc une projection orthographique (M&S 7.1), et non
perspective. Elle est cadrée sur l'objet et la pochette.

Deux artefacts classiques, et leurs remèdes :
- « acné » (des points s'ombrent eux-mêmes, en rayures) : la carte est discrète, la surface
  enregistrée et le point testé ne tombent pas exactement au même endroit. On ajoute un
  biais de profondeur, et on décale le point le long de sa normale (« normal offset ») ;
- bords en escalier (un texel de la carte = un bloc d'ombre) : PCF. On fait le test pour
  plusieurs texels voisins et on moyenne les RÉSULTATS (0 ou 1), pas les profondeurs : on
  obtient une visibilité entre 0 et 1, et une pénombre douce.

La pochette elle-même n'est pas dessinée par nous (c'est l'image de la webcam) : elle sert de
« receveur d'ombre ». Pour chaque pixel de la pochette, on retrouve le point 3D du plan de la
pochette par intersection rayon-plan (le rayon de la caméra qui passe par ce pixel), on le
teste dans la carte, et on assombrit l'image webcam s'il est à l'ombre.
"""

from dataclasses import dataclass

import numpy as np

from pochettes_ar.rendu.rasterisation import rasteriser
from pochettes_ar.rendu.shading import normaliser
from pochettes_ar.rendu.zbuffer import Tampons

TAILLE_CARTE = 384  # texels de côté
DEMI_POCHETTE = 0.5  # la pochette est le carré [-0.5, 0.5]² du plan y = 0
FORCE_OMBRE = 0.55  # part de la lumière retirée à la pochette dans l'ombre (lumière ambiante)
# Noyau PCF : les 3 x 3 texels autour du point (pénombre d'environ 3 texels).
_PCF = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]


@dataclass
class CarteOmbre:
    """Carte d'ombre d'un objet, et de quoi y projeter un point du repère de la pochette."""

    profondeur: np.ndarray  # (n, n) z de la surface la plus proche de la lumière, inf si vide
    base: np.ndarray  # (3, 3) lignes u, v, w : repère de la lumière (w = vers la lumière)
    origine: np.ndarray  # (2,) coin (u, v) de la carte
    texel: float  # taille d'un texel, en largeurs de pochette
    d_min: float  # profondeurs (distance le long de -w) ramenées dans [-1, 1]
    d_max: float
    occupe: tuple  # (u_min, u_max, v_min, v_max) de la zone où l'objet projette une ombre

    def projeter(self, points):
        """Points du repère pochette (n, 3) -> (colonne, ligne) dans la carte, et z dans [-1, 1]."""
        luv = points @ self.base.T
        col = (luv[:, 0] - self.origine[0]) / self.texel
        lig = (luv[:, 1] - self.origine[1]) / self.texel
        z = 2.0 * (-luv[:, 2] - self.d_min) / (self.d_max - self.d_min) - 1.0
        return col, lig, z

    def visibilite(self, points, normales=None):
        """Part de lumière reçue (0 : ombre, 1 : éclairé) par chaque point (n, 3), filtrée par PCF."""
        if normales is not None:
            # Décalage le long de la normale : 1.5 texel, contre l'acné sur l'objet lui-même.
            points = points + 1.5 * self.texel * normales
        col, lig, z = self.projeter(points)
        n = self.profondeur.shape[0]
        biais = 2.0 * self.texel * 2.0 / (self.d_max - self.d_min)  # ~2 texels de profondeur
        z = z - biais
        # Texel le plus proche (borné pour que ses 8 voisins existent), en indice « à plat ».
        c = np.clip(np.rint(col).astype(np.int64), 1, n - 2)
        l_ = np.clip(np.rint(lig).astype(np.int64), 1, n - 2)
        centre = l_ * n + c
        carte = self.profondeur.ravel()
        eclaire = np.zeros(len(points))
        for dl, dc in _PCF:
            eclaire += z <= carte[centre + (dl * n + dc)]
        return eclaire / len(_PCF)


def _repere_lumiere(direction):
    """Base orthonormée (u, v, w) avec w = direction vers la lumière (M&S 2.4.7)."""
    w = normaliser(np.asarray(direction, dtype=np.float64))
    haut = np.array([0.0, 0.0, 1.0]) if abs(w[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = normaliser(np.cross(haut, w))
    return np.stack([u, np.cross(w, u), w])


def calculer_carte(sommets, triangles, direction, tampons=None, taille=TAILLE_CARTE):
    """Passe de la lumière : sommets (V, 3) dans le repère de la pochette (déjà animés)."""
    base = _repere_lumiere(direction)
    coins = np.array([[sx * DEMI_POCHETTE, 0.0, sz * DEMI_POCHETTE] for sx in (-1, 1) for sz in (-1, 1)])
    luv_objet = sommets @ base.T
    luv = np.concatenate([luv_objet, coins @ base.T])
    # Cadrage orthographique : la carte couvre l'objet et la pochette, avec une petite marge.
    bas, haut = luv[:, :2].min(axis=0), luv[:, :2].max(axis=0)
    cote = float((haut - bas).max()) * 1.04 + 1e-6
    origine = (bas + haut) / 2 - cote / 2
    texel = cote / (taille - 1)
    d = -luv[:, 2]
    d_min, d_max = float(d.min()) - 0.01, float(d.max()) + 0.01

    if tampons is None or tampons.largeur != taille:
        tampons = Tampons(taille, taille)
    tampons.effacer()
    ecran = np.stack([(luv_objet[:, 0] - origine[0]) / texel, (luv_objet[:, 1] - origine[1]) / texel], axis=1)
    z = 2.0 * (-luv_objet[:, 2] - d_min) / (d_max - d_min) - 1.0
    # Toutes les faces, avant ET arrière : une face tournée vers la lumière ou non projette la
    # même ombre, et certains modèles de la bibliothèque ne sont pas fermés. Projection
    # orthographique : w = 1 pour tous les sommets.
    rasteriser(tampons, ecran[triangles], z[triangles], np.ones(triangles.shape))
    occupe = (float(luv_objet[:, 0].min()), float(luv_objet[:, 0].max()),
              float(luv_objet[:, 1].min()), float(luv_objet[:, 1].max()))
    return CarteOmbre(tampons.profondeur.copy(), base, origine, texel, d_min, d_max, occupe), tampons


def pixels_pochette_ombre(carte, vue, K_inv, largeur, hauteur, libres):
    """Receveur d'ombre : pixels (ys, xs) de la pochette où l'objet peut projeter une ombre,
    et leur visibilité. libres (hauteur, largeur) : pixels non couverts par un objet."""
    R, c = vue[:3, :3], vue[:3, 3]
    # 1. Zone utile du plan : les 4 coins de la zone occupée de la carte, suivis le long de la
    #    lumière jusqu'au plan y = 0, puis bornés à la pochette.
    u0, u1, v0, v1 = carte.occupe
    w = carte.base[2]
    zone = []
    for u in (u0, u1):
        for v in (v0, v1):
            p = u * carte.base[0] + v * carte.base[1]
            zone.append(p - (p[1] / w[1]) * w)  # point du plan y = 0 sur la même ligne de lumière
    zone = np.clip(np.array(zone), -DEMI_POCHETTE, DEMI_POCHETTE)
    x0, x1, z0, z1 = zone[:, 0].min(), zone[:, 0].max(), zone[:, 2].min(), zone[:, 2].max()
    if x1 - x0 < 1e-6 or z1 - z0 < 1e-6:
        return None
    # 2. Rectangle de l'écran qui contient cette zone (projection de ses 4 coins).
    rect = np.array([[x, 0.0, z] for x in (x0, x1) for z in (z0, z1)]) @ R.T + c
    if (rect[:, 2] <= 1e-3).any():
        return None
    px = rect @ np.linalg.inv(K_inv).T
    px = px[:, :2] / px[:, 2:3]
    xa, xb = int(max(np.floor(px[:, 0].min()), 0)), int(min(np.ceil(px[:, 0].max()), largeur - 1))
    ya, yb = int(max(np.floor(px[:, 1].min()), 0)), int(min(np.ceil(px[:, 1].max()), hauteur - 1))
    if xa > xb or ya > yb:
        return None
    ys, xs = np.mgrid[ya:yb + 1, xa:xb + 1]
    ys, xs = ys.ravel(), xs.ravel()
    garde = libres[ys, xs]
    ys, xs = ys[garde], xs[garde]
    # 3. Intersection rayon-plan (M&S 4.4) : le rayon de l'œil r(t) = t K⁻¹ (x, y, 1) coupe le
    #    plan de la pochette (normale n = 2e colonne de R, passant par c) en t = n·c / n·d.
    d = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64) @ K_inv.T
    n = R[:, 1]
    t = (c @ n) / (d @ n)
    points = (t[:, None] * d - c) @ R  # retour dans le repère pochette : Rᵀ (P - c)
    sur = (t > 0) & (np.abs(points[:, 0]) <= DEMI_POCHETTE) & (np.abs(points[:, 2]) <= DEMI_POCHETTE)
    ys, xs, points = ys[sur], xs[sur], points[sur]
    points[:, 1] = 0.0
    return ys, xs, carte.visibilite(points)
