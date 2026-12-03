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
from numba import njit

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
    """Receveur d'ombre : pixels (ys, xs) de la pochette à l'ombre (visibilité < 1), et leur
    visibilité. libres (hauteur, largeur) : pixels non couverts par un objet."""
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
    # 3. Pour chaque pixel libre du rectangle : point de la pochette vu par ce pixel, puis test
    #    dans la carte. Ces pixels peuvent être des centaines de milliers (pochette vue de près) :
    #    la boucle est compilée par Numba, comme celle du rasteriseur.
    n = carte.profondeur.shape[0]
    biais = 2.0 * carte.texel * 2.0 / (carte.d_max - carte.d_min)
    taille = (yb - ya + 1) * (xb - xa + 1)
    ys, xs, vis = np.empty(taille, np.int64), np.empty(taille, np.int64), np.empty(taille)
    k = _recevoir(carte.profondeur.ravel(), n, carte.base, carte.origine, carte.texel, carte.d_min,
                  carte.d_max, biais, np.ascontiguousarray(K_inv), np.ascontiguousarray(R), c,
                  xa, xb, ya, yb, libres, ys, xs, vis)
    return ys[:k], xs[:k], vis[:k]


@njit(cache=True)
def _recevoir(carte, n, base, origine, texel, d_min, d_max, biais, K_inv, R, c, xa, xb, ya, yb, libres,
              ys, xs, vis):
    """Pixels de la pochette à l'ombre (au moins en partie) : remplit ys, xs, vis et renvoie leur
    nombre. Mêmes calculs que CarteOmbre.projeter et CarteOmbre.visibilite, pixel par pixel."""
    # Normale du plan de la pochette dans le repère caméra (2e colonne de R), et n·c.
    nx, ny, nz = R[0, 1], R[1, 1], R[2, 1]
    n_c = nx * c[0] + ny * c[1] + nz * c[2]
    k = 0
    for y in range(ya, yb + 1):
        for x in range(xa, xb + 1):
            if not libres[y, x]:
                continue
            # Intersection rayon-plan (M&S 4.4) : le rayon de l'œil r(t) = t d, d = K⁻¹ (x, y, 1),
            # coupe le plan de la pochette (normale n, passant par c) en t = n·c / n·d.
            dx = K_inv[0, 0] * x + K_inv[0, 1] * y + K_inv[0, 2]
            dy = K_inv[1, 0] * x + K_inv[1, 1] * y + K_inv[1, 2]
            dz = K_inv[2, 0] * x + K_inv[2, 1] * y + K_inv[2, 2]
            n_d = nx * dx + ny * dy + nz * dz
            if abs(n_d) < 1e-12:
                continue
            t = n_c / n_d
            if t <= 0:
                continue
            # Retour dans le repère de la pochette : Rᵀ (P - c), sur le plan y = 0.
            px, py, pz = t * dx - c[0], t * dy - c[1], t * dz - c[2]
            qx = R[0, 0] * px + R[1, 0] * py + R[2, 0] * pz
            qz = R[0, 2] * px + R[1, 2] * py + R[2, 2] * pz
            if abs(qx) > DEMI_POCHETTE or abs(qz) > DEMI_POCHETTE:
                continue
            # Projection dans la carte (repère de la lumière), puis PCF 3x3.
            u = base[0, 0] * qx + base[0, 2] * qz
            v = base[1, 0] * qx + base[1, 2] * qz
            w = base[2, 0] * qx + base[2, 2] * qz
            col = min(max(int(np.rint((u - origine[0]) / texel)), 1), n - 2)
            lig = min(max(int(np.rint((v - origine[1]) / texel)), 1), n - 2)
            z = 2.0 * (-w - d_min) / (d_max - d_min) - 1.0 - biais
            eclaire = 0
            for dl in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if z <= carte[(lig + dl) * n + col + dc]:
                        eclaire += 1
            if eclaire < 9:
                ys[k], xs[k], vis[k] = y, x, eclaire / 9.0
                k += 1
    return k
