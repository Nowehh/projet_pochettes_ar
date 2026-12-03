# Album Covers AR

Hold an album cover in front of a webcam: the program recognizes it, works out how it is held in space, and draws an animated 3D object for that album on top of it, live.

![An album cover on a table with a 3D object standing on it and casting a shadow, drawn by our engine](docs/images/hero.jpg)

*Rendered by our engine: models from the library, placed by hand, with cast shadows on the cover.*

The project was built for a computer graphics course, based on Marschner & Shirley, *Fundamentals of Computer Graphics*. Its one rule is this: **computer vision may use OpenCV, but the whole 3D rendering is written by hand** in Python. That covers projection, rasterization, z-buffer, shading, textures and shadows, done with NumPy, plus Numba to compile our own per-pixel loop. No OpenGL, no 3D engine.

The code, comments and identifiers are in French. This README and [docs/concepts.md](docs/concepts.md) explain them in English.

## What it does

- **Five reference albums** (Abbey Road, Rumours, Nevermind, OK Computer, Random Access Memories), recognized from the start. Their object is composed by the AI like any other cover; the earlier hand-built models remain available (key `g`).
- **Any other cover.** It is detected as a large still square, straightened, and tracked at once.
  - A local vision AI describes it; the album is named only if MusicBrainz and the official cover confirm it.
  - A local text AI composes an object, built from **existing 3D models** (762 CC0 low-poly models) plus simple shapes.
  - Everything runs on the laptop through [Ollama](https://ollama.com), in about 50 seconds, in the background.
- **Cast shadows** by shadow mapping with soft edges (PCF), on the object and on the cover. They cost 2 to 5 ms per frame.
- **Versions.** A generated object can be regenerated (key `r`), and every version is kept (key `v`).
- **Real time.** 30 to 45 ms per frame at 1280×720 on a Mac M4 (25 to 30 frames per second). Recognition takes most of it; our renderer takes 8 to 17 ms.

Every addition can be switched off to get the earlier behaviour back:

| Key | Effect |
| --- | --- |
| `o` | Shadows off: the original light, identical to before |
| `b` | Primitives only, with no model library |
| `g` | The 5 reference albums: AI-composed object → TripoSR model → hand-built model |

## How a frame is processed

```
webcam frame
  │  vision (OpenCV)
  ├─ 1. recognize   ORB keypoints → Lowe ratio test → votes → RANSAC homography → 4 corners
  ├─ 2. pose        solvePnP (corners ↔ unit square) → rotation + translation, smoothed over time
  │  image synthesis (our code)
  ├─ 3. shadow map  depth render from the light (our rasterizer)
  ├─ 4. render      model → cover → camera → clip → NDC → viewport; cull; rasterize; z-buffer;
  │                 Blinn-Phong + textures + shadow test (deferred shading)
  └─ 5. composite   object over the frame; cover pixels in shadow darkened → display
```

## Install and run

You need macOS or Linux, [uv](https://docs.astral.sh/uv/) and a webcam. Python 3.12 or newer is installed by uv.

```bash
git clone https://github.com/Nowehh/projet_pochettes_ar.git
cd projet_pochettes_ar
uv run python -m pochettes_ar.main            # webcam 0
uv run python -m pochettes_ar.main --camera 1 # another webcam
uv run python -m pochettes_ar.main --image photo.jpg
```

The five reference albums work with nothing else. Unknown covers need the local AI:

```bash
brew install ollama && brew services start ollama
ollama pull qwen3-vl:8b-instruct   # vision
ollama pull qwen3:8b               # text
ollama pull embeddinggemma         # library search (~620 MB)
uv run python -m outils.importer_bibliotheque   # model library, ~330 MB download, ~1 min
```

Without Ollama, an unknown cover gets a fallback object (a record player). Without the library, objects are made of primitives only. Wifi is only used to name the album (MusicBrainz).

### Keys

| Key | Action |
| --- | --- |
| `a` | Show the 3D axes of the cover |
| `l` | Pose smoothing on / off |
| `o` | Shadows on / off |
| `b` | Next objects: library + primitives, or primitives only |
| `r` | Regenerate the object of the cover in view |
| `v` | Next version of that object |
| `n` | Capture the cover placed in the guide frame |
| `g` | The 5 reference albums: AI-composed, TripoSR or hand-built model |
| `i` `c` `m` `p` `d` | Info panel, outline, model, pause, automatic discovery |
| `q` | Quit |

## Code map

| Folder | Role |
| --- | --- |
| `pochettes_ar/vision/` | OpenCV side: capture, recognition (`reconnaissance.py`), pose (`pose.py`), smoothing (`lissage.py`), unknown-cover detection (`decouverte.py`), calibration |
| `pochettes_ar/rendu/` | **Our renderer**: matrices (`transformations.py`), camera and projection (`camera.py`), rasterizer (`rasterisation.py`, Numba), z-buffer, textures, Blinn-Phong (`shading.py`), shadows (`ombres.py`), orchestration (`pipeline.py`) |
| `pochettes_ar/scene/` | Meshes and our OBJ loader (`maillage.py`), primitives, animations, album → model catalogue |
| `pochettes_ar/generation/` | Unknown covers: Ollama client, description, identification (MusicBrainz), library search (`bibliotheque.py`), composition, mesh construction, background generator with versions |
| `pochettes_ar/main.py` | Main loop: capture → recognize → pose → render → composite → display |
| `outils/` | Scripts: model generation, library import, cover download, viewer |
| `tests/` | 124 pytest tests, none of which needs the AI |

## Tests

```bash
uv run pytest           # 124 tests, a few seconds, no AI
uv run pytest -m lent   # one end-to-end test with the real local AI (~1 min)
```

The rendering tests check results known in advance. For example, a projected point must land exactly where the pinhole model puts it. The z-buffer must give the same image in any drawing order. A perspective-correct position must reproject onto its own pixel. The surface under a floating plate must be in shadow.

## Concepts

[docs/concepts.md](docs/concepts.md) explains each step with its formulas and links it to the book's chapters.

## Credits

- 3D model library: [Quaternius](https://quaternius.com) low-poly packs, CC0, through [OpenGameArt](https://opengameart.org/users/quaternius). They are downloaded by `outils/importer_bibliotheque.py` and not stored in this repository.
- Local AI models through [Ollama](https://ollama.com): Qwen3-VL 8B, Qwen3 8B, EmbeddingGemma.
- Album metadata: [MusicBrainz](https://musicbrainz.org) and the [Cover Art Archive](https://coverartarchive.org).
- Album covers are the property of their owners. They are included only as recognition references for this course project.
- Approach for library-based composition: Yang et al., [Holodeck](https://arxiv.org/abs/2312.09067), CVPR 2024.
