# KineSync

**From a song to a music-video storyboard.** KineSync takes an audio track and produces a shot-by-shot
storyboard: where the cuts fall, what each shot shows, a drawn panel for every shot, and a cut list an
editor can import.

```
song ──► Stage 1: timeline ─────────► Stage 2: shot content ─────────► panels ─────────► storyboard
         (diffusion over audio)        (causal transformer)             (Sana-Sprint)     sheet + cut list
         cuts, motion, colour,         scale, camera moving,            one image         HTML, PNG contact
         brightness, saturation        setting/subject/action/          per shot          sheet, CSV, EDL
         at 25 fps                     lighting/style tags
```

CS787 course project. Data: 553 music videos (35.7 h, 239 artists, 5 genres), split by artist into
429 train / 61 val / 63 test videos.

> **Lyrics are for use inside our group only. Do not publish or share them.** The lyric files, and every
> storyboard, sheet and cut list (they contain lyric lines), are git-ignored for this reason.

---

## Try it: clone and double-click (Windows)

```bash
git clone https://github.com/Saket-KP/Kinesync.git
```

Then double-click **`run_portal.bat`** in the cloned folder. A browser tab opens at <http://127.0.0.1:7860>:
upload a song, pick a genre, and click **Make storyboard**. Keep the black window open while you use the
portal; close it to stop.

- **First run:** the script finds Python 3.10–3.13 (install [Python 3.13](https://www.python.org/downloads/)
  if you have none, ticking *Add python.exe to PATH*). It creates `.venv` in the folder and installs the
  pinned packages from `requirements.txt`, including PyTorch with CUDA when an NVIDIA GPU is present and a
  bundled ffmpeg. That's about 3 GB of downloads and 5–15 minutes, once.
- **First song:** the AI models download from Hugging Face (Sana-Sprint 1.6B, CLAP, SigLIP, MiniLM and
  Whisper base, about 10 GB, once; no account needed). After that, a 3-minute song takes about 5–8 minutes
  for one storyboard on a 4 GB laptop GPU.
- **Without an NVIDIA GPU**, everything runs except drawing: the panels are text placeholders.
- Everything the portal needs is in the repository: the trained Stage 1 and Stage 2 weights, the
  calibrated cut threshold and the small caches (see below). The dataset itself is not needed to make
  storyboards for new songs.
- `run_portal.bat setup` only sets up (or repairs) the environment. To use a Python environment you
  already have, set `KINESYNC_PYTHON` to its `python.exe` before running the script.

---

## Repository layout

```
Kinesync/
├── run_portal.bat          double-click: sets up .venv on the first run, then starts the portal
├── requirements.txt        pinned packages (PyTorch is installed separately by run_portal.bat)
├── weights/stage1/         the released Stage 1 checkpoint (weights only) and its cut threshold
│
├── data_processing/        Data team: video download, audio/video feature extraction, shot labelling
│   ├── download_videos.py      builds the candidate list and downloads videos (yt-dlp, ≤480p)
│   ├── kinesync/               extract_audio, extract_video (cut detection), label_shots (CLIP tags), whisper_worker
│   ├── tools/merge_release.py  artist-level splits and train-only normalisation stats
│   └── README.md               the data release card (sizes, grids, known limitations)
│
├── common/                 Stage 1 shared code: config, dataset, features, splits, manifest
├── timeline/               Stage 1: the timeline diffusion model
│   ├── model.py, diffusion.py  EDGE-style transformer denoiser (adaLN-Zero), DDPM cosine schedule, DDIM sampling
│   ├── train.py, sample.py     training loop; full-song generation from overlapping 30 s windows
│   ├── evaluate.py, peakpick.py  evaluation protocol; cut read-out (peak picking, threshold calibration)
│   └── configs/stage1_w30.yaml the configuration of the final run
├── data_v2/                Stage 1 data root: splits.csv, norm_stats.json, stats/, vocab/ (features/ not in git)
│
└── Stage 2/Kinesync/       Stage 2 and everything after it
    ├── kinesync/
    │   ├── pipeline.py         ONE COMMAND: song → Stage 1 → Stage 2 → panels → sheet
    │   ├── stage1/             bridge.py runs the real Stage 1 from here; adapter.py reads its output; mock.py
    │   ├── stage2/             model, dataset, train, evaluate, sample (shot-content model)
    │   ├── render/             prompt building, CLAP audio context, panel rendering, SigLIP redraw check
    │   ├── output/             storyboard sheet, contact sheet, cut list (CSV + EDL), timecode
    │   ├── features/extract.py audio extractor for new (uploaded) songs
    │   ├── portal/app.py       local web portal: upload a song, get a storyboard
    │   └── eval/               metrics and probes
    ├── configs/            stage2/*.yaml (runs and ensembles), render.yaml, sampling.yaml, versions.yaml (pinned models)
    ├── vocab/, stats/, splits.csv, artist_splits.csv   copies of the release's files (identical to data_v2/)
    └── tests/              pytest suite
```

## Weights and data

**In the repository** (enough to make storyboards for any new song). The folders these live in are
git-ignored, so these files were added with `git add -f`; do the same to update them:

| What | Path | Size |
|---|---|---|
| Stage 1 checkpoint, step 20,000, weights only (no optimizer state) | `weights/stage1/best.pt` | 40 MB |
| Its cut threshold, calibrated on 20 val songs | `weights/stage1/best_threshold.json` | — |
| Stage 2 ensembles used by the portal: self-attention and cross-attention | `Stage 2/Kinesync/checkpoints/stage2/{final,cross}/{seed1234,seed1,seed2,d128}.pt` | 8 files, 106 MB |
| Small caches: CLAP context, palette tertiles, redraw thresholds (numbers only) | `Stage 2/Kinesync/cache/` | < 100 KB |

A local training run in `runs/stage1_w30/` takes priority over `weights/stage1/best.pt`.

**Not in the repository** (git-ignored: too large, not ours to republish, or containing lyrics). Needed only
to train, to evaluate, or to run songs from the dataset by id (`--video_id`):

| What | Where it goes | Size |
|---|---|---|
| Release features, one `.npz` per video | `data_v2/features/` (Stage 1) **and** `Stage 2/Kinesync/features/` (Stage 2) | 553 files |
| Release shots and lyrics | `Stage 2/Kinesync/shots/`, `Stage 2/Kinesync/lyrics/` | 553 + 553 files |
| Full Stage 1 training checkpoint (with optimizer state, for resuming) | `runs/stage1_w30/best.pt`, `last.pt` | 126 MB each |
| The "strict" Stage 2 ensemble | `Stage 2/Kinesync/checkpoints/stage2/strict/` | 4 files |

Instead of copying the release into `Stage 2/Kinesync/`, you can point Stage 2 at a folder that holds the
full release (`features/`, `shots/`, `lyrics/`, `splits.csv`, `stats/`, `vocab/`):
`export KINESYNC_ROOT=/path/to/kinesync_data_v2`. Stage 2 then also writes its intermediate files
(`stage1/`, `stage2/`, `cache/`) there.

## Setup

Tested on Windows 11, Python 3.13.5, an RTX 3050 laptop GPU (4 GB) and CUDA 12.8. Every model fits in
4 GB; the full pipeline peaks at about 3.2 GB of GPU memory. Exact model revisions and library versions
are pinned in [`Stage 2/Kinesync/configs/versions.yaml`](Stage%202/Kinesync/configs/versions.yaml).

On Windows, `run_portal.bat setup` does all of this. By hand (any OS):

```bash
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt pytest
```

(Use the `cuXXX` build of PyTorch that matches your GPU driver, or `/whl/cpu` without a GPU. Install
PyTorch first so nothing in `requirements.txt` replaces it.) On Linux/macOS the interpreter is
`.venv/bin/python`. The commands below write `python` for the environment's interpreter.

New songs (`--audio`, the portal) need an `ffmpeg` on PATH. `run_portal.bat` copies the one bundled with
`imageio-ffmpeg` into `.venv/Scripts/`.

The first run downloads the panel model, Sana-Sprint 1.6B, plus SigLIP, CLAP and MiniLM from Hugging Face.
Build the lyric-embedding cache once:

```bash
cd "Stage 2/Kinesync"
python -m kinesync.stage2.lyric_cache
```

## Quick start: one song, end to end

From `Stage 2/Kinesync/`:

```bash
# a song from the dataset
python -m kinesync.pipeline --video_id v0309 --n_samples 3 --out outputs/

# any audio file
python -m kinesync.pipeline --audio path/to/song.mp3 --genre pop --n_samples 3 --out outputs/
```

This runs the whole chain:

1. **Stage 1** loads its checkpoint (`runs/stage1_w30/best.pt` if you trained one, else the released
   `weights/stage1/best.pt`) and generates the song's timeline (cuts plus 4 motion and colour channels at
   25 fps). The cut threshold is set on 20 **val** songs so the generated cut rate matches the real one,
   and cached next to the checkpoint as `best_threshold.json`; the released one ships with its threshold.
2. **Stage 2** samples the content of every shot from the music, the lyrics and Stage 1's timeline.
3. **Render**: one panel per shot (Sana-Sprint, about 4 s per panel on a 4 GB GPU).
4. **Output**: the storyboard sheet and the cut list.

Each of the `n_samples` samples is a different Stage 1 draw (seed `k`), so the samples differ in cut
placement as well as content.

Useful options:

| Option | Effect |
|---|---|
| `--timing stage1` / `--timing real` | Shot timing from Stage 1 (the default when a checkpoint exists), or copied from the real video (dataset songs only; not generated) |
| `--stage1_ckpt PATH` | Use another Stage 1 checkpoint |
| `--stage1_threshold X` | Fixed cut threshold instead of the calibrated one |
| `--regen_stage1` | Regenerate Stage 1 output even if a current one exists |
| `--image_model sdxl-turbo` | SDXL-Turbo panels instead of Sana-Sprint |
| `--ckpt configs/stage2/cross_ensemble.yaml` | The cross-attention Stage 2 ensemble (default: `final_ensemble.yaml`) |
| `--clap_context off\|add\|only` | How much the audio (CLAP) drives panel prompts |
| `--placeholder` | Text placeholders instead of images (no GPU needed) |

With no Stage 1 checkpoint, the pipeline falls back to a mock Stage 1 (`kinesync/stage1/mock.py`), and every
sheet that used it says **MOCK Stage 1**.

### Output (`outputs/{video_id}_s{k}/`)

| File | What it is |
|---|---|
| `storyboard.html` | Self-contained, print-friendly sheet: one row per shot with panel, in/out timecode, duration, scale, camera, tags, palette, audio description and lyric |
| `contact_sheet.png` | All panels on one image |
| `cutlist.csv`, `cutlist.edl` | Cut list; the EDL is CMX 3600 at 25 fps (**experimental**, not yet tested in an editor) |
| `panels/panel_NNN.png` | Full-size panels and `manifest.json` |
| `storyboard.json`, `prompts.jsonl`, `render_log.json` | Machine-readable storyboard, the prompt for each panel, render settings and peak GPU memory |

Stage 1's own output for the song goes to `stage1/{video_id}_s{k}_timeline.npy` (T × 5, raw units) and
`_timeline_shots.json`.

### Portal

```bash
cd "Stage 2/Kinesync"
python -m kinesync.portal.app        # then open http://127.0.0.1:7860
```

Upload an audio file (mp3, wav, m4a, flac, ogg, aac or opus, up to 60 MB). Pick a genre and the number of
storyboards, and the job page shows progress and then the results. It runs on this machine only;
uploads go to `uploads/` and results to `outputs/portal/`.

## Running each stage separately

### Stage 1: timeline (from the repository root)

| Step | Command |
|---|---|
| Train | `python -m timeline.train --config timeline/configs/stage1_w30.yaml` → `runs/stage1_w30/{best,last}.pt`, `log.jsonl` |
| Resume | `python -m timeline.train --config timeline/configs/stage1_w30.yaml --resume runs/stage1_w30/last.pt` |
| Sample | `python -m timeline.sample --config timeline/configs/stage1_w30.yaml --ckpt runs/stage1_w30/best.pt --video v0309 --out out/` |
| Evaluate | `python -m timeline.evaluate --config timeline/configs/stage1_w30.yaml --ckpt runs/stage1_w30/best.pt --out runs/stage1_w30/eval` |
| Stage 1 for Stage 2 | `cd "Stage 2/Kinesync" && python -m kinesync.stage1.bridge --video_id v0309 --samples 0 1 2` |

Final run: 30 s windows with a 20 s hop, 6 layers, d = 256, batch 32, 20,000 steps, about 12 h on the RTX 3050.

### Stage 2: shot content (from `Stage 2/Kinesync/`)

| Step | Command |
|---|---|
| Overfit check | `python -m kinesync.stage2.train --config configs/stage2/run_A.yaml --overfit 5 --steps 400` |
| Train | `python -m kinesync.stage2.train --config configs/stage2/run_A.yaml` (or `run_C.yaml`) |
| Evaluate | `python -m kinesync.stage2.evaluate --runs run_A run_C --split test` → `results/stage2_eval.{json,md}` |
| Probes | `python -m kinesync.eval.probes` |
| Sample storyboards | `python -m kinesync.stage2.sample --split test --n_samples 3` |
| Render one storyboard | `python -m kinesync.render.panels --storyboard stage2/v0309_s0_storyboard.json` |
| Sheet + cut list | `python -m kinesync.output.sheet --dir outputs/v0309_s0` |
| Features for a new song | `python -m kinesync.features.extract path/to/song.mp3 --genre pop` |

### Data processing (`data_processing/`)

The data team's code that built the release: download (`download_videos.py`), audio features, CLAP and
Whisper lyrics (`kinesync/extract_audio.py`, `whisper_worker.py`), cut detection with PySceneDetect's
content detector and video features (`kinesync/extract_video.py`), CLIP shot labels (`kinesync/label_shots.py`,
`calibration.py`), and the merge with artist splits and train-only stats (`tools/merge_release.py`).
See [`data_processing/README.md`](data_processing/README.md) for the release's statistics and limitations.

## Results

**Stage 2, on the 63 test songs** (26 artists, 9,033 shots; 95% CIs from an artist bootstrap; teacher
forcing with real shot spans):

| Model | Scale macro-F1 | Moving F1 | Tag mAP: setting | subject | action | lighting | style |
|---|---|---|---|---|---|---|---|
| Genre prior (floor) | 0.126 | 0.441 | 0.092 | 0.147 | 0.127 | 0.091 | 0.125 |
| Final ensemble | **0.368** [0.336, 0.390] | **0.818** [0.781, 0.853] | **0.228** | **0.290** | **0.271** | **0.279** | **0.295** |

The ensemble was chosen on val only. The `stage1` rows of that evaluation used
the mock Stage 1's kinetics; they have not yet been re-run with the trained Stage 1.

**Stage 1, final run** (training-loop read-out on 2 val videos at a fixed 0.25 threshold; the protocol to
quote is `timeline.evaluate`, not yet run on this checkpoint):

| | Value |
|---|---|
| Best val loss | 0.1214 (step 20,000) |
| Cut threshold, set on 20 val songs | 0.378 (generated 35.6 vs real 35.5 cuts/min) |
| Shot-length W1 | 0.374 s |
| Beat alignment (BAS) | generated 0.200 vs real 0.264 |

## Known limitations

- **Stage 1's cut rate varies a lot between samples and songs.** On v0309, seeds 0–4 gave 4.7 to 25 cuts/min
  (the real video: 21). Some 30 s windows come out with no cuts at all. On 10 val songs outside the 20 used
  for the threshold, it averaged about 18 cuts/min against about 30 real.
- Shot labels (scale, camera moving, tags) are automatic (CLIP-based) and were not checked by hand; `moving`
  uses a placeholder threshold. The 20 tags are the data team's vocabulary.
- Sections are plain segment numbers (no verse/chorus labels), and `downbeat_phase` is all zeros (see
  `data_processing/README.md`).
- Lyrics come from Whisper `base` on the full mix; 35 songs whose language was not en/es have their lyrics
  masked.
- The EDL export has not been tested in an editing program.
- `configs/versions.yaml` still lists `stage1: MOCK`; the pipeline now uses the trained Stage 1 whenever a
  checkpoint exists.

## Rules for working on this repository

- Use `splits.csv` as it is; never re-split. Load `stats/norm_train.json`; never recompute it.
- Never tune thresholds, settings or checkpoints on the test split. Calibration uses val.
- Do not publish lyrics, or anything that contains them (storyboards, sheets, cut lists).
- Pin new models and libraries in `Stage 2/Kinesync/configs/versions.yaml`.

## Tests

```bash
cd "Stage 2/Kinesync"
python -m pytest tests -m "not slow"     # the fast suite; drop -m to include the slow overfit test
```

The suite covers the adapter, the Stage 1 bridge (a tiny Stage 1 model run end to end on CPU), Stage 2
sampling, the outputs and the portal.
