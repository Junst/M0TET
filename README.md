# M0TET

Role-agnostic multi-pitch estimation for vocal ensembles: from a mixture of up to five singers, M0TET returns one
F0 track per singer. It needs no Soprano/Alto/Tenor/Bass labels. Each of its 5 output slots follows one voice
within a 30 s segment, and a 64-d timbre embedding per slot links the slots across segments, so a slot follows
the same singer through a whole song.

[![arXiv](https://img.shields.io/badge/arXiv-2612.08680-b31b1b?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2612.08680) ![AAAI 2027 Oral](https://img.shields.io/badge/AAAI_2027-Oral-1f4e9c) [![Project page](https://img.shields.io/badge/Project-Page-2ea44f?logo=googlechrome&logoColor=white)](https://junst.github.io/M0TET/) [![GitHub](https://img.shields.io/badge/GitHub-Code-181717?logo=github&logoColor=white)](https://github.com/Junst/M0TET) [![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffcc4d)](https://huggingface.co/solbon1212/m0tet)

## Install

```bash
git clone https://github.com/Junst/M0TET.git && cd M0TET
pip install -e .            # torch, torchaudio, safetensors, huggingface_hub, ...
```

The weights are on the Hugging Face Hub, [`solbon1212/m0tet`](https://huggingface.co/solbon1212/m0tet) (folder
`linear/`), and download on first use.

## Usage

```python
import soundfile as sf
from m0tet import M0TET

model = M0TET.from_pretrained()                 # solbon1212/m0tet, subfolder "linear"; GPU if available
audio, sr = sf.read("ensemble.wav")             # any sample rate, mono or stereo
out = model.transcribe(audio, sr)

out["f0"]          # (5, T) F0 in Hz per slot, 0 where the slot is silent
out["times"]       # (T,) frame times in seconds (hop 256 at 44.1 kHz, about 5.8 ms)
out["voicing"]     # (5, T) voicing probability
out["timbre"]      # (5, 64) mean timbre embedding per slot
```

Command line:

```bash
python examples/transcribe.py ensemble.wav --out ensemble_f0.csv --plot ensemble_f0.png
```

Options of `transcribe`: `segment_sec` (default 30, the training length), `voicing_threshold` (default 0.5),
`stitch` (default on; off leaves each segment's slot order as the network produced it) and `decoder`.

`decoder="viterbi"` (default) decodes one smooth path per slot through the pitch bins, so a slot no longer jumps
for a few frames onto another singer's pitch and back. It charges 0.15 per 20-cent bin of change between frames and
at most 6 for any larger jump, and unvoiced frames carry no evidence. On the jaCappella validation split and
Cantoria it leaves per-voice pitch F1 unchanged and removes 70–85% of these short excursions. `decoder="argmax"`
decodes each frame on its own, as in the paper's tables.
`M0TET.from_pretrained("path/to/folder", subfolder="linear")` loads a local copy of the Hub folder.

## Model

- Input: 44.1 kHz audio as a linear-frequency STFT (n_fft 2048, hop 256, first 360 bins, up to 7.7 kHz) plus the
  frame-to-frame phase difference.
- Network: conv pre-net, 12-block Conformer with rotary position encoding (dim 256), and 5 slot heads, each with a
  361-way pitch classifier (20-cent bins from C1, 32.7 Hz), a voicing logit and a 64-d timbre embedding.
  19.5M parameters.
- Training: utterance-level permutation-invariant matching of slots to voices, plus a slot-batch contrastive loss
  on the timbre embeddings. Data: jaCappella (training split), ACappellaSet, Cantoria, a Korean ensemble set and
  solo-voice subsets, plus synthetic ensemble mixtures built from JVS-MuSiC and IdolSongsJp solo voices and from
  jaCappella training stems of different songs, with RMVPE reference F0 (pYIN for the Korean set). 200 epochs,
  final checkpoint.

## Results

Per-voice pitch F1 (50-cent tolerance, slots matched to reference voices) on the jaCappella test split, by the
number of simultaneous voices:

| voices | 2 | 3 | 4 | 5 | all |
|---|---|---|---|---|---|
| pitch F1 | .950 | .917 | .878 | .807 | .918 |

## Limitations

- Slots are not SATB roles. Which slot a voice lands in is arbitrary; use pitch range or the timbre embeddings
  to name them.
- Trained on a cappella singing. Accompaniment, heavy reverb or more than five voices are out of distribution.
- Stitching across segments can swap two slots when two voices have similar timbre; check `slot_perms`.

## License

The code is released under the [MIT License](LICENSE). The model weights on the Hugging Face Hub
([`solbon1212/m0tet`](https://huggingface.co/solbon1212/m0tet)) are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)
(non-commercial use only), as the training data include corpora restricted to non-commercial use (e.g., jaCappella).

## Citation

```bibtex
@misc{koh2026m0tetroleagnosticmultipitchestimation,
      title={M0TET: Role-agnostic Multi-pitch Estimation for Vocal Ensembles}, 
      author={Junyoung Koh and Hao-Wen Dong},
      year={2026},
      eprint={2612.08680},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2612.08680}, 
}

@misc{koh2026revisitinginputtimefrequencyrepresentations,
      title={Revisiting Input Time-frequency Representations in Multi-pitch Estimation for Vocal Ensembles}, 
      author={Junyoung Koh and Hao-Wen Dong},
      year={2026},
      eprint={2610.03656},
      archivePrefix={arXiv},
      primaryClass={cs.SD},
      url={https://arxiv.org/abs/2610.03656}, 
}
```
