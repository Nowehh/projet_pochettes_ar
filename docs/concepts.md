# Concepts

This page explains the ideas behind each step, in the order a webcam frame goes through them. "M&S" is Marschner & Shirley, *Fundamentals of Computer Graphics*. The file named at each step holds the code, with longer explanations in its docstrings (in French).

## 1. Recognizing the cover (vision, OpenCV)

`pochettes_ar/vision/reconnaissance.py`

1. **ORB keypoints.** ORB finds distinctive corners in the frame. It summarizes the neighbourhood of each one by a 256-bit binary descriptor, robust to rotation and scale. Two descriptors are compared by Hamming distance.
2. **Lowe's ratio test.** For each point of the frame we take the two nearest descriptors among the reference covers. The match is kept only if `d1 < 0.75 · d2`, that is, if it is clearly better than the second choice.
3. **Votes.** Each kept match votes for its cover. Covers with at least 10 votes become candidates.
4. **RANSAC homography.** A flat cover seen in perspective is related to its reference image by a homography (a 3×3 matrix). RANSAC fits it on random sets of 4 matches and keeps the one most matches agree with (within 5 px). We accept the cover with at least 15 inliers, which must be at least 25 % of the matches. The homography maps the reference corners to the 4 corners of the cover in the frame.

Many false matches look plausible one by one; RANSAC only keeps the ones that agree with each other.

## 2. Pose of the cover (vision, OpenCV)

`pochettes_ar/vision/pose.py`, `pochettes_ar/vision/lissage.py`

- **solvePnP.** We know the 3D corners of the cover in its own frame, the unit square `[-0.5, 0.5]²` of the plane `y = 0`, and their 2D positions in the image. Given the camera matrix `K`, solvePnP finds the rotation and translation from the cover to the camera. Without calibration, `K` assumes a 60° horizontal field of view and the image centre.
- **Smoothing.** The corners shake by a fraction of a pixel, and a tall object amplifies it. We average the pose over time with an exponential moving average:
  - The translation is averaged as a plain vector.
  - The rotation is averaged with unit quaternions (normalized linear interpolation), because averaging rotation matrices does not give a rotation.
  - The weight adapts: strong smoothing when the pose barely moves, almost none during a real movement.
  - One-frame flips, caused by the planar pose ambiguity, are rejected.

## 3. Our rendering pipeline (M&S ch. 7, 8, 9, 11)

`pochettes_ar/rendu/`

### Viewing transformations (`transformations.py`, `camera.py`, M&S ch. 7)

```
model ──M_model──▶ cover ──M_view──▶ camera ──P──▶ clip ──÷w──▶ NDC ──M_viewport──▶ pixels
```

- `M_model` places each animated part on the cover; it is one matrix per part, changing over time.
- `M_view` is the solvePnP pose.
- `P` is built from `K`. After the division by `w = Z`, a point lands exactly on the pixel the pinhole model predicts: `u = fx·X/Z + cx`. Depth becomes `z_ndc = A + B/Z`, with −1 at the near plane and +1 at the far plane.
- We keep OpenCV's camera convention (x right, y down, z forward) all the way, so that `K` and the pose apply without conversion.
- Normals are transformed by the inverse transpose of the model matrix.

### Culling and rasterization (`pipeline.py`, `rasterisation.py`, M&S 8.1)

- We drop triangles with a vertex behind the near plane, back faces (signed screen area ≥ 0) and triangles outside the image.
- For each triangle we scan the pixels of its bounding box. A pixel centre is inside when the three edge functions have the same sign, and these values give the barycentric coordinates (α, β, γ).
- This per-pixel loop is the only code compiled by Numba. It is still our own algorithm.

### Z-buffer (`zbuffer.py`, M&S 8.2.3)

Each pixel keeps the smallest `z_ndc` seen so far and the id of that triangle. The result does not depend on the drawing order (this is tested).

### Perspective-correct interpolation (M&S 9.2)

Screen barycentric coordinates are not the 3D ones: equal steps on the screen are not equal steps on a slanted triangle. We interpolate `attribute/w` and `1/w` linearly on the screen, then divide:

```
attribute = (α·a0/w0 + β·a1/w1 + γ·a2/w2) / (α/w0 + β/w1 + γ/w2)
```

Without this, textures slide on slanted triangles (about 120 px of error in our test).

### Deferred shading: Blinn-Phong (`shading.py`, M&S 5.2–5.3, 10.2)

After rasterization, each covered pixel interpolates the position, normal and UV of its triangle, then computes:

```
L = ka·kd + V · I · ( kd·max(0, n·l) + ks·max(0, n·h)^p )      with  h = (l + v) / |l + v|
```

- The normal is renormalized in each pixel (Phong shading).
- `kd` comes from the texture, sampled bilinearly, times the material colour.
- `V` is the visibility from the shadow map (next section). It dims only the direct light, so shadows keep the ambient term and are not black.

## 4. Cast shadows: shadow mapping + PCF (M&S ch. 11)

`pochettes_ar/rendu/ombres.py`

A point is in shadow when something lies between it and the light. This is a visibility question, like the one the z-buffer solves, but seen from the light (Williams, 1978).

1. **Light pass.** We rasterize the object again with our own rasterizer, into a 384×384 depth buffer placed at the light. The light is directional, so the projection is orthographic: the light frame is built from the light direction, and `w = 1`. Every face is drawn, front or back. The result, the shadow map, stores in each texel the depth of the surface closest to the light.
2. **Camera pass.** For each shaded pixel, we project its 3D point into the shadow map, like a texture lookup, and compare depths. If the point is further from the light than the stored depth, it is in shadow.
3. **Shadow acne.** The map is discrete, so a surface can shadow itself in stripes. We subtract a depth bias of about 2 texels and push the point by 1.5 texels along its normal before the test.
4. **PCF** (percentage-closer filtering, Reeves 1987). We test the 3×3 neighbouring texels and average the 9 *results*, not the depths. The visibility goes from 0 to 1, which gives soft edges.
5. **The cover receives the shadow.** The cover is not a mesh, it is the webcam image. For each pixel of the cover, we cast the camera ray `d = K⁻¹ (u, v, 1)` and intersect it with the cover plane: `t = (n·c) / (n·d)`, where `n` is the plane normal and `c` a point of the plane, both in camera space. We test the point `t·d` in the shadow map and darken the webcam pixel by up to 55 %.

Shadows cost 2 to 5 ms per frame at 1280×720. The cover test can cover hundreds of thousands of pixels when the cover is close, so that loop is compiled by Numba, like the rasterizer. When shadows are on, the light comes from the side (`(0.75, 1, 0.3)` in cover coordinates) so the shadow can be seen. With key `o` the original light `(0.4, 1, 0.6)` comes back, and so does the original image.

## 5. Objects for unknown covers (local AI)

`pochettes_ar/generation/`

1. **Discovery** (`vision/decouverte.py`). A large convex quadrilateral that stays still for about 0.7 s is found with Canny edges on each colour channel and Douglas-Peucker simplification. A homography straightens it to 600×600 px, and that image becomes a new ORB reference, so it is tracked at once.
2. **Description** (`description.py`). Qwen3-VL 8B answers JSON that follows a schema:
   - a short description;
   - the text it can read;
   - the album it thinks it is;
   - 1 to 4 concrete objects, in English.
3. **Identification** (`identification.py`). The album name is kept only when it is confirmed. Either the text read on the cover matches a MusicBrainz release, or the album the AI suggests exists on MusicBrainz and its official cover from the Cover Art Archive matches ours by ORB + homography. When neither holds, no name is better than a wrong one.
4. **Library search** (`bibliotheque.py`). The library holds 762 CC0 low-poly models from Quaternius, normalized at import:
   - centred, largest side = 1;
   - at most 4,000 triangles;
   - inside-out models flipped, detected by a negative signed volume `Σ a·(b×c)/6`.

   Each model name and each object word becomes a vector with EmbeddingGemma. We rank models by cosine similarity and keep those above 0.48, a threshold measured on good and bad pairs. A rule for English compound nouns drops false friends: "zebra crossing" is a crossing, not a zebra. Without the embedding model, the search falls back to word matching.
5. **Composition** (`composition.py`). Qwen3 8B receives the description and the candidate models, grouped by object. It answers JSON with at most 8 pieces. Each piece is a primitive (box, sphere, cylinder, cone) or a library model, with a position, size, rotation and colour. This follows the idea of [Holodeck](https://arxiv.org/abs/2312.09067) (CVPR 2024): retrieve existing assets with a language model and build only what is missing. Every value is validated; an invented model id becomes a box. If no model is found, the original primitives-only composer is used.
6. **Construction** (`construction.py`). Our code builds the mesh:
   - library models are loaded by our OBJ loader and scaled uniformly, so they keep their proportions;
   - plain grey models are tinted with the colour the AI chose;
   - the whole object is normalized to stand on the cover.
7. **Versions** (`generateur.py`). Everything runs in a background thread, so the webcam stays live.
   - Every version is stored in `cache/pochettes/<id>/pochette.json`, and the chosen one is also exported as `objet.obj`.
   - Key `r` composes again with a higher temperature (0.9), from the same description, in about 35 s.
   - Key `v` switches between versions instantly.

## Timings (MacBook Air M4, 1280×720)

| Step | Time |
| --- | --- |
| Whole frame, from capture to display (5 reference covers) | 30–37 ms |
| Keypoint matching, per known cover | ~1.5 ms |
| Rendering an object, no shadows | 6–14 ms |
| Shadows (light pass + tests) | +2 to +5 ms |
| New object for an unknown cover (background) | ~50 s |
| Regeneration (background) | ~35 s |
