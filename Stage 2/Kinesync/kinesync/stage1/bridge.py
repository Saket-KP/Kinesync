"""Run the real Stage 1 (the repo's `timeline/` diffusion model) from the Stage 2 pipeline.

The Stage 1 code lives at the repo root (`timeline/`, `common/`); this package lives in `Stage 2/Kinesync`.
This module puts the repo root on sys.path, rebuilds the Stage 1 model from a checkpoint, generates a
full-song timeline and writes it where the adapter reads it:

    stage1/{vid}_s{k}_timeline.npy   (T, 5) float32, raw units, channels cut, flow, color_drift,
                                     brightness, saturation (Stage 1's OUT_CHANNELS), 25 fps
    stage1/{vid}_s{k}_timeline_shots.json   {"shots": [{"start", "end", "duration"}], "fps", "mock": false, ...}

Same layout as `python -m timeline.sample --out` (which writes {vid}_timeline.npy for one sample), so
either can feed Stage 2. Nothing in `timeline/` or `common/` is changed.

Cut readout is Stage 1's own: `pick_cuts` on the cut channel (local maxima above a threshold, at least
0.25 s apart), then `cuts_to_shots`. The threshold is calibrated on VAL songs exactly as
`timeline.evaluate` does (mean real cuts/min of 20 val songs) and cached next to the checkpoint.

Songs in the release are loaded with Stage 1's `load_song`. Uploaded songs (not in the release) have
only audio features, so their conditioning is built with Stage 1's `build_cond` from the extractor's
file; no video features are needed for generation.

    python -m kinesync.stage1.bridge --video_id v0309 --samples 0 1
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from kinesync.common import REPO_ROOT, data_root, load_features

FINAL_ROOT = REPO_ROOT.parent.parent          # Kinesync-Final/, which holds timeline/ and common/
# A local training run (runs/, git-ignored) wins; weights/stage1/best.pt is the released checkpoint that
# ships with the repo (step 20,000 of stage1_w30, weights only, with its val-calibrated cut threshold).
DEFAULT_CKPTS = ("runs/stage1_w30/best.pt", "runs/stage1_w30/last.pt", "runs/stage1/best.pt",
                 "runs/stage1/last.pt", "weights/stage1/best.pt")
N_CALIB = 20                                  # val songs used to calibrate the cut threshold (as evaluate.py)


def _stage1():
    """Import the Stage 1 package from the repo root."""
    if not (FINAL_ROOT / "timeline" / "sample.py").exists():
        raise FileNotFoundError(f"Stage 1 code not found at {FINAL_ROOT / 'timeline'}")
    if str(FINAL_ROOT) not in sys.path:
        sys.path.insert(0, str(FINAL_ROOT))
    import common.config as C
    import common.dataset as D
    import common.features as F
    import timeline.diffusion as Df
    import timeline.model as M
    import timeline.peakpick as P
    import timeline.sample as S
    return C, D, F, Df, M, P, S


def default_ckpt() -> Path | None:
    """The newest Stage 1 checkpoint the repo has (KINESYNC_STAGE1_CKPT overrides)."""
    import os
    env = os.environ.get("KINESYNC_STAGE1_CKPT")
    if env:
        return Path(env) if Path(env).exists() else None
    for rel in DEFAULT_CKPTS:
        p = FINAL_ROOT / rel
        if p.exists():
            return p
    return None


def _config(ck: dict, C):
    """Config stored in the checkpoint (train.save_ckpt), with the data root made absolute."""
    cfg = C.Config()
    for section, values in (ck.get("config") or {}).items():
        sub = getattr(cfg, section, None)
        if sub is None:
            continue
        for k, v in (values or {}).items():
            if hasattr(sub, k):
                setattr(sub, k, v)
    root = Path(cfg.data.root)
    cfg.data.root = str(root if root.is_absolute() else FINAL_ROOT / root)
    cfg.validate()
    return cfg


def _device(pref: str | None):
    import torch
    if pref:
        return torch.device(pref)
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > 1.5 * 2 ** 30:               # leave the GPU to a training run if one is using it
            return torch.device("cuda")
    return torch.device("cpu")


class Stage1:
    def __init__(self, ckpt: str | Path, device: str | None = None, guidance: float | None = None,
                 steps: int | None = None, ema: bool = False):
        import torch
        self.C, self.D, self.F, Df, M, self.P, self.S = _stage1()
        self.ckpt = Path(ckpt)
        ck = torch.load(self.ckpt, map_location="cpu", weights_only=False)
        self.step = ck.get("step")
        self.cfg = _config(ck, self.C)
        self.device = _device(device)
        self.model = M.build_model(self.cfg).to(self.device)
        M.load_checkpoint_into(self.model, M.pick_weights(ck, ema), quiet=True)
        self.model.eval()
        d = self.cfg.diffusion
        self.diff = Df.GaussianDiffusion(d.timesteps, d.cosine_s, d.vel_loss_weight, self.device)
        stats = None if self.cfg.train.normalize == "none" else self.F.load_norm_stats(self.cfg.data.root)
        self.norm = self.F.Normaliser(stats, self.cfg.train.normalize)
        self.guidance = d.guidance if guidance is None else guidance
        self.steps = d.ddim_steps if steps is None else steps
        self.index = __import__("common.manifest", fromlist=["load_index"]).load_index(self.cfg.data.root)

    def close(self):
        import torch
        del self.model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------------------------------------------------------- songs
    def song(self, vid: str, genre: str | None = None, root=None):
        if vid in self.index:
            return self.D.load_song(self.cfg.data.root, self.cfg, vid, self.norm)
        raw = load_features(vid, root)                     # an uploaded song: audio features only
        cond = self.norm.norm_cond(self.F.build_cond(raw, self.cfg))
        T = cond.shape[0]
        return self.D.Song(video_id=vid, genre=self.F.genre_id(genre or ""),
                           x=np.zeros((T, self.cfg.data.n_out_ch), np.float32), cond=cond,
                           cut_times=np.zeros(0), beat_times=np.asarray(raw.get("beat_times", []), float),
                           duration_s=T / self.cfg.data.fps)

    def generate(self, song, seed: int) -> np.ndarray:
        x = self.S.generate_song(self.model, self.diff, self.cfg, song, device=self.device,
                                 normaliser=self.norm, guidance=self.guidance, steps=self.steps,
                                 progress=False, seed=seed)
        if not np.isfinite(x).all():
            raise ValueError(f"{song.video_id}: Stage 1 produced non-finite values")
        return x

    # ------------------------------------------------------------ threshold
    def threshold(self, override: float | None = None, log=print) -> float:
        """Cut threshold calibrated on VAL (never test), cached beside the checkpoint per step."""
        if override is not None:
            return float(override)
        cache = self.ckpt.with_name(self.ckpt.stem + "_threshold.json")
        if cache.exists():
            c = json.loads(cache.read_text())
            if c.get("step") == self.step and c.get("guidance") == self.guidance and c.get("steps") == self.steps:
                return float(c["threshold"])
        from common.splits import videos_in_split
        vids = videos_in_split(self.cfg.data.root, "val")[:N_CALIB]
        log(f"[stage1] calibrating the cut threshold on {len(vids)} val songs (once per checkpoint)")
        chans, durs, real = [], [], []
        for i, v in enumerate(vids):
            s = self.song(v)
            chans.append(self.generate(s, seed=1000 + i)[:, 0])
            durs.append(s.duration_s)
            real.append(self.P.cuts_per_minute(s.cut_times, s.duration_s))
        target = float(np.mean(real))
        thr, cpm = self.P.calibrate_threshold(chans, durs, target, self.cfg.data.fps)
        cache.write_text(json.dumps({"threshold": thr, "val_real_cpm": target, "val_gen_cpm": cpm,
                                     "step": self.step, "guidance": self.guidance, "steps": self.steps,
                                     "n_songs": len(vids)}, indent=1))
        log(f"[stage1] val real {target:.1f} cuts/min -> threshold {thr:.3f} ({cpm:.1f} cuts/min)")
        return float(thr)


def _ckpt_id(ckpt) -> dict:
    p = Path(ckpt).resolve()
    return {"stage1_ckpt": str(p), "stage1_ckpt_mtime": int(p.stat().st_mtime)}


def is_current(shots_json, ckpt) -> bool:
    """True if this shots file came from the real Stage 1 with this exact checkpoint file (same path and
    modification time), so it can be reused. Mock files and files from another checkpoint are not."""
    if shots_json is None or not Path(shots_json).exists():
        return False
    try:
        meta = json.loads(Path(shots_json).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if meta.get("mock", True):
        return False
    want = _ckpt_id(ckpt)
    return all(meta.get(k) == v for k, v in want.items())


def write_sample(vid: str, k: int, x: np.ndarray, shots: list[dict], meta: dict, root=None) -> Path:
    d = Path(root or data_root()) / "stage1"
    d.mkdir(parents=True, exist_ok=True)
    x = x.astype(np.float32).copy()
    x[:, 1:3] = np.maximum(x[:, 1:3], 0.0)                 # flow, colour drift are magnitudes
    x[:, 3:5] = np.clip(x[:, 3:5], 0.0, 1.0)               # brightness, saturation are in [0, 1]
    np.save(d / f"{vid}_s{k}_timeline.npy", x)
    js = d / f"{vid}_s{k}_timeline_shots.json"     # not _s{k}_shots.json: that name belongs to the mock
    js.write_text(json.dumps({"video_id": vid, "sample": k, "shots": shots, "mock": False, **meta}, indent=1))
    return js


def generate(vid: str, ks, ckpt, genre: str | None = None, root=None, device=None, threshold=None,
             guidance=None, steps=None, seed: int = 0, log=print) -> list[Path]:
    """Generate Stage 1 samples `ks` for one song and write them for the adapter."""
    s1 = Stage1(ckpt, device=device, guidance=guidance, steps=steps)
    try:
        thr = s1.threshold(threshold, log)
        song = s1.song(vid, genre, root)
        out = []
        for k in ks:
            x = s1.generate(song, seed=seed + int(k))
            cuts = s1.P.pick_cuts(x[:, 0], s1.cfg.data.fps, thr)
            shots = s1.P.cuts_to_shots(cuts, song.duration_s)
            meta = {"fps": s1.cfg.data.fps, "channels": list(s1.C.OUT_CHANNELS),
                    **_ckpt_id(s1.ckpt), "stage1_step": s1.step, "threshold": thr,
                    "guidance": s1.guidance, "ddim_steps": s1.steps, "seed": seed + int(k),
                    "device": str(s1.device)}
            out.append(write_sample(vid, int(k), x, shots, meta, root))
            log(f"[stage1] {vid} sample {k}: {len(shots)} shots, "
                f"{60 * len(cuts) / max(song.duration_s, 1e-6):.1f} cuts/min (step {s1.step}, {s1.device})")
        return out
    finally:
        s1.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video_id", required=True)
    ap.add_argument("--samples", type=int, nargs="+", default=[0])
    ap.add_argument("--ckpt", default=None, help="Stage 1 checkpoint (default: newest in runs/)")
    ap.add_argument("--genre", default=None, help="needed only for songs outside the release")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    ckpt = a.ckpt or default_ckpt()
    if ckpt is None:
        raise SystemExit("no Stage 1 checkpoint: train one (python -m timeline.train) or pass --ckpt")
    generate(a.video_id, a.samples, ckpt, a.genre, device=a.device, threshold=a.threshold)


if __name__ == "__main__":
    main()
