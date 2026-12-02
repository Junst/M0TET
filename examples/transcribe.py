"""Transcribe a vocal-ensemble recording: one F0 track per singer.

    python examples/transcribe.py song.wav --out song_f0.csv [--plot song_f0.png]

The CSV has a time column and one F0 column per slot (Hz, 0 = silent). Slots are not SATB roles; a slot follows
one singer through the whole file."""
import argparse

import numpy as np
import soundfile as sf

from m0tet import M0TET

ap = argparse.ArgumentParser()
ap.add_argument("audio")
ap.add_argument("--out", required=True, help=".csv or .npz")
ap.add_argument("--model", default="solbon1212/m0tet", help="Hub repo or local folder")
ap.add_argument("--subfolder", default="linear")
ap.add_argument("--device", default=None)
ap.add_argument("--plot", default=None, help="optional .png of the tracks")
ap.add_argument("--decoder", default="viterbi", choices=["viterbi", "argmax"])
a = ap.parse_args()

model = M0TET.from_pretrained(a.model, subfolder=a.subfolder, device=a.device)
audio, sr = sf.read(a.audio, dtype="float32")
out = model.transcribe(audio, sr, decoder=a.decoder)
if a.out.endswith(".npz"):
    np.savez(a.out, **out)
else:
    V = out["f0"].shape[0]
    np.savetxt(a.out, np.column_stack([out["times"], out["f0"].T]), delimiter=",", fmt="%.4f",
               header="time," + ",".join(f"slot{v}" for v in range(V)), comments="")
active = [v for v in range(out["f0"].shape[0]) if (out["f0"][v] > 0).mean() > 0.05]
print(f"{len(out['times'])} frames, {len(active)} active slots -> {a.out}")
if a.plot:
    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 4))
    for v in range(out["f0"].shape[0]):
        f = np.where(out["f0"][v] > 0, out["f0"][v], np.nan)
        plt.plot(out["times"], f, ".", ms=1, label=f"slot {v}")
    plt.yscale("log"); plt.xlabel("time (s)"); plt.ylabel("F0 (Hz)"); plt.legend(markerscale=8)
    plt.tight_layout(); plt.savefig(a.plot, dpi=150)
