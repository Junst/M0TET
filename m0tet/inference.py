"""M0TET inference: one F0 track per singer from a vocal-ensemble recording.

The model sees 30 s segments (its training length). Within a segment each of the 5 slots follows one voice; across
segments the slot order is arbitrary, so consecutive segments are aligned by Hungarian matching of their per-slot
mean timbre embeddings (the same stitching used in the paper's long-form evaluation)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.functional as AF
import yaml
from scipy.optimize import linear_sum_assignment

from .decode import viterbi_bins
from .network import CENTS_PER_BIN, F_REF, build_features, build_network

DEFAULT_REPO = "solbon1212/m0tet"
DEFAULT_SUBFOLDER = "linear"


def _slot_means(timbre: torch.Tensor, voicing: torch.Tensor) -> torch.Tensor:
    """(T, V, D), (T, V) voicing prob -> (V, D) voicing-weighted mean timbre, zero for slots that are never voiced."""
    w = voicing[..., None]
    m = F.normalize((timbre * w).sum(0) / w.sum(0).clamp_min(1e-6), dim=-1, eps=1e-8)
    return m * (voicing.sum(0) >= 0.5)[:, None]


class M0TET(nn.Module):
    """Frozen M0TET.

        model = M0TET.from_pretrained()                      # linear-STFT checkpoint from the Hugging Face Hub
        out = model.transcribe(audio, sr)                    # audio: (L,) or (L, C) array at any sample rate
        out["f0"]       # (5, T) Hz per slot, 0 where the slot is silent
        out["times"]    # (T,) seconds (hop 256 at 44.1 kHz, about 5.8 ms)
    """

    def __init__(self, cfg: dict, state_dict: Dict[str, torch.Tensor]):
        super().__init__()
        self.cfg = cfg
        self.feat, self.model = build_features(cfg), build_network(cfg)
        self.model.load_state_dict(state_dict)
        self.sr, self.hop = int(cfg["data"]["sample_rate"]), int(cfg["features"]["hop_length"])
        self.num_bins = int(cfg["model"]["num_bins"])
        self.eval().requires_grad_(False)

    @classmethod
    def from_pretrained(cls, repo_or_dir: str = DEFAULT_REPO, subfolder: Optional[str] = DEFAULT_SUBFOLDER,
                        revision: Optional[str] = None, token: Optional[str] = None,
                        device: Union[str, torch.device, None] = None) -> "M0TET":
        """Load model.safetensors + train_config.yaml from a local folder or a Hub repo (subfolder "linear")."""
        from safetensors.torch import load_file
        d = Path(repo_or_dir) / (subfolder or "")
        if d.is_dir():
            weights, config = d / "model.safetensors", d / "train_config.yaml"
        else:
            from huggingface_hub import hf_hub_download
            get = lambda f: hf_hub_download(repo_or_dir, f, subfolder=subfolder, revision=revision, token=token)
            weights, config = get("model.safetensors"), get("train_config.yaml")
            try:                                      # the Hub counts downloads by the repo's top-level config.json
                hf_hub_download(repo_or_dir, "config.json", revision=revision, token=token)
            except Exception:
                pass
        cfg = yaml.safe_load(open(config))
        if not cfg["features"].get("linear_bins", False):
            raise ValueError("this package runs the linear-STFT M0TET checkpoints (subfolder 'linear')")
        m = cls(cfg, load_file(str(weights)))
        return m.to(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    def train(self, mode: bool = True):
        return super().train(False)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.no_grad()
    def segment(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Raw network outputs for one segment of 44.1 kHz audio (L,): pitch_logits (T, V, K+1),
        voicing_logits (T, V), timbre_emb (T, V, D)."""
        o = self.model(self.feat(x[None].to(self.device)))
        return {k: o[k][0].float() for k in ("pitch_logits", "voicing_logits", "timbre_emb")}

    def decode_f0(self, pitch_logits: torch.Tensor, peak: Optional[torch.Tensor] = None) -> torch.Tensor:
        """(T, V, K+1) -> (T, V) Hz: posterior-weighted mean of the 9 bins around the peak (20 cents per bin).
        `peak` (T, V) gives the centre bin (e.g. a Viterbi path); by default the per-frame argmax."""
        p = pitch_logits[..., : self.num_bins].softmax(-1)
        k = p.argmax(-1) if peak is None else peak
        idx = (k[..., None] + torch.arange(-4, 5, device=k.device)).clamp(0, self.num_bins - 1)
        w = p.gather(-1, idx)
        cents = (idx.float() * CENTS_PER_BIN * w).sum(-1) / w.sum(-1).clamp_min(1e-8)
        return F_REF * 2 ** (cents / 1200)

    @torch.no_grad()
    def transcribe(self, audio: Union[np.ndarray, torch.Tensor], sr: int, segment_sec: float = 30.0,
                   voicing_threshold: float = 0.5, stitch: bool = True,
                   decoder: str = "viterbi") -> Dict[str, np.ndarray]:
        """Returns times (T,), f0 (V, T) Hz with 0 = silent, voicing (V, T) probability, timbre (V, D) per-slot
        mean embedding over the whole input, and slot_perms (n_segments, V) applied by the stitching.
        decoder: "viterbi" (default; one smooth path per slot, see m0tet.decode) or "argmax" (per frame)."""
        if decoder not in ("viterbi", "argmax"):
            raise ValueError("decoder must be 'viterbi' or 'argmax'")
        x = torch.as_tensor(audio, dtype=torch.float32)
        if x.ndim == 2:                                          # (L, C) as returned by soundfile
            x = x.mean(1) if x.shape[1] < x.shape[0] else x.mean(0)
        if sr != self.sr:
            x = AF.resample(x, sr, self.sr)
        n_hop = max(1, round(segment_sec * self.sr / self.hop))
        span = n_hop * self.hop                                  # whole hops, so segments tile the frame grid
        segs: List[Dict[str, torch.Tensor]] = []
        for s in range(0, max(1, x.shape[0]), span):
            o = self.segment(x[s: s + span])
            last = s + span >= x.shape[0]
            segs.append({k: v if last else v[:n_hop] for k, v in o.items()})

        V = segs[0]["voicing_logits"].shape[-1]
        perms, prev = [np.arange(V)], None
        for i, o in enumerate(segs):
            vp = o["voicing_logits"].sigmoid()
            cur = _slot_means(o["timbre_emb"], vp)
            if stitch and prev is not None:
                _, col = linear_sum_assignment(-(prev @ cur.T).cpu().numpy())
                perm = torch.as_tensor(col, device=vp.device)
                segs[i] = o = {k: v.index_select(1, perm) for k, v in o.items()}
                cur = cur.index_select(0, perm)
                perms.append(col)
            elif prev is not None:
                perms.append(np.arange(V))
            prev = cur

        pl = torch.cat([o["pitch_logits"] for o in segs])
        vp = torch.cat([o["voicing_logits"] for o in segs]).sigmoid()
        tb = torch.cat([o["timbre_emb"] for o in segs])
        voiced = vp > voicing_threshold
        peak = None
        if decoder == "viterbi":
            peak = viterbi_bins(pl.transpose(0, 1), voiced.t(), self.num_bins).t()
        f0 = self.decode_f0(pl, peak) * voiced
        T = f0.shape[0]
        return {"times": np.arange(T) * self.hop / self.sr,
                "f0": f0.T.cpu().numpy(), "voicing": vp.T.cpu().numpy(),
                "timbre": _slot_means(tb, vp).cpu().numpy(), "slot_perms": np.stack(perms)}
