"""The only place downstream code reads Stage 1 output.

Contract (handoff section 2): stage1/{vid}_s{k}.npz with cut, flow, color_drift, brightness,
saturation (T,) in raw units on a 25 fps grid, and stage1/{vid}_s{k}_shots.json.
Also read as is: the real Stage 1's own output (`python -m timeline.sample --out "Stage 2/Kinesync/stage1"`),
{vid}_timeline.npy (T, 5) + {vid}_shots.json, so no conversion step is needed.
When the real Stage 1 lands and writes something else, change only this file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kinesync.common import KIN_KEYS, data_root

DEFAULT_FPS = 25


def decode_cuts(cut: np.ndarray, fps: float, thresh: float = 0.5, min_shot_s: float = 0.25):
    """Peak-pick the cut channel (fallback when no shots file exists): local maxima above
    `thresh`, at least `min_shot_s` apart. Returns cut times in seconds."""
    c = np.asarray(cut, dtype=np.float64)
    peaks = [i for i in range(1, len(c) - 1)
             if c[i] >= thresh and c[i] >= c[i - 1] and c[i] > c[i + 1]]
    if len(c) > 1 and c[-1] >= thresh and c[-1] > c[-2]:
        peaks.append(len(c) - 1)
    out = []
    for i in peaks:
        t = i / fps
        if t >= min_shot_s and (not out or t - out[-1] >= min_shot_s):
            out.append(t)
    return np.array(out)


# Channel order of timeline.sample's (T, 5) array: common.config.OUT_CHANNELS in the Stage 1 code.
TIMELINE_CHANNELS = ("cut", "flow", "color_drift", "brightness", "saturation")


def find_stage1(vid: str, k: int, root=None) -> tuple[Path | None, Path | None]:
    """(array file, shots file) for sample k, or (None, None). Real Stage 1 output wins over the
    contract's .npz, which in practice is only ever written by the mock. Looks for, in order:
         stage1/{vid}_s{k}_timeline.npy   + stage1/{vid}_s{k}_timeline_shots.json  (Stage 1 via bridge.py)
         stage1/{vid}_timeline.npy        + stage1/{vid}_shots.json         (timeline.sample --out, k = 0 only)
         stage1/{vid}_s{k}.npz            + stage1/{vid}_s{k}_shots.json    (contract / mock)"""
    d = Path(root or data_root()) / "stage1"
    cands = [(d / f"{vid}_s{k}_timeline.npy", d / f"{vid}_s{k}_timeline_shots.json")]
    if k == 0:
        cands.append((d / f"{vid}_timeline.npy", d / f"{vid}_shots.json"))
    cands.append((d / f"{vid}_s{k}.npz", d / f"{vid}_s{k}_shots.json"))
    for arr, js in cands:
        if arr.exists():
            return arr, (js if js.exists() else None)
    return None, None


def load_stage1(vid: str, k: int, root=None) -> dict:
    """Returns {"fps", "T", "duration", "flow", ..., "cut", "shots": [(start, end)], "mock"}.

    Reads either layout (see `find_stage1`): the contract's {vid}_s{k}.npz, or what
    `python -m timeline.sample --out <dir>` writes, {vid}_timeline.npy + {vid}_shots.json."""
    d = Path(root or data_root()) / "stage1"
    arr, js = find_stage1(vid, k, root)
    if arr is None:
        raise FileNotFoundError(f"no Stage 1 output for {vid} sample {k} in {d}")
    if arr.suffix == ".npz":
        with np.load(arr) as z:
            out = {key: z[key].astype(np.float32) for key in ("cut",) + KIN_KEYS}
            fps = float(z["fps"]) if "fps" in z.files else DEFAULT_FPS
            mock = bool(z["mock"]) if "mock" in z.files else False
    else:                                        # timeline.sample: (T, 5) in OUT_CHANNELS order, raw units
        x = np.load(arr).astype(np.float32)
        if x.ndim != 2 or x.shape[1] != len(TIMELINE_CHANNELS):
            raise ValueError(f"{arr}: expected (T, {len(TIMELINE_CHANNELS)}), got {x.shape}")
        out = {key: x[:, i] for i, key in enumerate(TIMELINE_CHANNELS)}
        fps, mock = DEFAULT_FPS, False
        if js is not None:
            with open(js, encoding="utf-8") as f:
                fps = float(json.load(f).get("fps", DEFAULT_FPS))
    T = len(out["cut"])
    dur = T / fps
    meta = {}
    if js is not None:
        with open(js, encoding="utf-8") as f:
            meta = json.load(f)
        shots = [(float(s["start"]), float(s["end"])) for s in meta["shots"]]
        mock = mock or bool(meta.get("mock", False))
    else:
        edges = np.concatenate([[0.0], decode_cuts(out["cut"], fps), [dur]])
        shots = list(zip(edges[:-1].tolist(), edges[1:].tolist()))
    shots = sorted(s for s in shots if s[1] > s[0])
    info = {k: meta[k] for k in ("stage1_step", "threshold", "guidance", "ddim_steps", "seed") if k in meta}
    if meta.get("stage1_ckpt"):
        info["checkpoint"] = Path(meta["stage1_ckpt"]).name
    out.update(fps=fps, T=T, duration=dur, shots=shots, mock=mock, source=arr.name, info=info)
    return out
