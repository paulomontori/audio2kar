"""The heavy steps, each run in its own process: if the GPU crashes, the CPU can take over.

This file is run by path, sometimes with the Python of a separate GPU environment where audio2kar itself is not
installed. So it must not import anything else from the package.

Usage: python -P worker.py separate|instruments|align|realign|rosvot AUDIO WORK_FOLDER MODE
       python -P worker.py probe MODE
"""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def load_audio(path, sr, mono):
    import librosa

    y, _ = librosa.load(str(path), sr=sr, mono=mono)
    return y


def device_of(mode):
    return {"cuda": "cuda", "cuda32": "cuda", "mps": "mps"}.get(mode, "cpu")


def write_json(path, data):
    """Writes to a temporary name first, so an interrupted run never leaves half a file behind."""
    partial = path.with_suffix(".partial.json")
    partial.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(partial, path)


def separate(audio, folder, device):
    """Splits the recording into vocals.wav and backing.wav."""
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    model = get_model("htdemucs")
    model.eval()
    sr = model.samplerate
    y = np.atleast_2d(load_audio(audio, sr, mono=False))
    if y.shape[0] == 1:
        y = np.repeat(y, 2, axis=0)
    x = torch.from_numpy(y[:2].astype("float32"))
    mean, std = x.mean(), x.std() + 1e-8
    with torch.no_grad():
        sources = apply_model(model, ((x - mean) / std)[None], device=device, split=True, overlap=0.25, progress=True)[
            0
        ]
    vocals = (sources[model.sources.index("vocals")].cpu() * std + mean).numpy()
    if not np.isfinite(vocals).all():
        raise RuntimeError("the separation produced invalid values")
    # loudness of the drums where they are loudest, so drums that only play in one section still count
    drums = (sources[model.sources.index("drums")].cpu() * std).numpy()
    seconds = max(1, drums.shape[1] // sr)
    loud = np.percentile([np.sqrt(np.mean(p**2)) for p in np.array_split(drums, seconds, axis=1)], 95)
    level = 20 * np.log10((loud + 1e-9) / (np.sqrt(np.mean((y[:2] - vocals) ** 2)) + 1e-9))
    write_json(folder / "drums.json", {"db": round(float(level), 1)})
    for name, sound in (("backing", y[:2] - vocals), ("vocals", vocals)):
        partial = folder / f"{name}.partial.wav"
        sf.write(str(partial), sound.T, sr)
        os.replace(partial, folder / f"{name}.wav")


def instruments(audio, folder, device):
    """Transcribes backing.wav into notes."""
    from dettato import Dettato

    result = Dettato.from_pretrained(device).transcribe(str(folder / "backing.wav"))
    tracks = []
    for t in result.tracks:
        notes = np.asarray(t.notes, float).reshape(-1, 4)
        if not np.isfinite(notes).all():
            raise RuntimeError("the transcription produced invalid values")
        tracks.append(
            {"name": t.name, "program": int(t.program), "drums": bool(t.is_drum), "notes": notes.round(4).tolist()}
        )
    if not any(t["notes"] for t in tracks):
        raise RuntimeError("no notes found")
    write_json(folder / "instruments.json", tracks)


def load_aligner(folder, device):
    import torch
    import torchaudio

    model = torchaudio.pipelines.MMS_FA.get_model(with_star=True).to(device).eval()
    voice = torch.from_numpy(load_audio(folder / "vocals.wav", 16000, mono=True).astype("float32"))
    return model, voice


def listen(model, voice, device):
    """How likely each letter is, every 20 ms."""
    import torch

    block, margin, parts = 20 * 16000, 2 * 16000, []
    with torch.inference_mode():
        for a in range(0, len(voice) - 1600, block):  # 20 s blocks, with 2 s of context on each side
            start, end = max(0, a - margin), min(len(voice), a + block + margin)
            out = model(voice[start:end][None].to(device))[0][0].float().cpu()
            cut = (a - start) // 320
            parts.append(out[cut : cut + min(block, len(voice) - a) // 320])
    emission = torch.cat(parts)
    if not torch.isfinite(emission).all():
        raise RuntimeError("the alignment produced invalid values")
    return emission


def find_words(emission, words):
    """For each [text, starts a line]: the confidence and the start of each letter, or None."""
    import torch
    import torchaudio

    tokens = torchaudio.pipelines.MMS_FA.get_dict(star="*")
    codes, owner = [], []
    for n, (text, starts_line) in enumerate(words):
        if starts_line:  # the star absorbs whatever is between lines: breathing, choir, ad libs
            codes.append(tokens["*"])
            owner.append(-1)
        for letter in text:
            if letter in tokens and letter not in "*-":
                codes.append(tokens[letter])
                owner.append(n)
    codes.append(tokens["*"])
    owner.append(-1)
    targets = torch.tensor([codes], dtype=torch.int32)
    path, scores = torchaudio.functional.forced_align(emission[None], targets, blank=0)
    found = [None] * len(words)
    for span, n in zip(torchaudio.functional.merge_tokens(path[0], scores[0].exp()), owner):
        if n >= 0:
            found[n] = (found[n] or []) + [(span.start * 0.02, float(span.score))]
    return [x and [round(float(np.mean([c for _, c in x])), 3), [round(s, 3) for s, _ in x]] for x in found]


def align(audio, folder, device):
    """Finds each word of known lyrics in the sound of the voice (MMS_FA model)."""
    model, voice = load_aligner(folder, device)
    words = json.loads((folder / "lyrics.json").read_text(encoding="utf-8"))
    times = find_words(listen(model, voice, device), words)
    write_json(folder / "aligned.json", {"lyrics": words, "times": times})


def realign(audio, folder, device):
    """Same as align, but each line is looked for only inside its own window: [start, end, words]."""
    model, voice = load_aligner(folder, device)
    windows = json.loads((folder / "windows.json").read_text(encoding="utf-8"))
    times = []
    for start, end, words in windows:
        sound = voice[int(start * 16000) : int(end * 16000)]
        try:
            found = find_words(listen(model, sound, device), words)
        except RuntimeError as e:  # a window too short for its words
            print(f"    Window at {start:.0f} s: {e}", flush=True)
            found = [None] * len(words)
        times.append([x and [x[0], [round(s + start, 3) for s in x[1]]] for x in found])
    write_json(folder / "realigned.json", {"windows": windows, "times": times})


def rosvot(audio, folder, device):
    """Runs the official ROSVOT inference on this song's vocals, never on a reference melody."""
    if device == "cpu":
        raise RuntimeError(
            "the official ROSVOT inference requires a CUDA/ROCm GPU; its published runner hardcodes cuda"
        )
    repo = Path(os.environ.get("AUDIO2KAR_ROSVOT", ""))
    script = repo / "inference" / "rosvot.py"
    if not script.exists():
        raise RuntimeError("set AUDIO2KAR_ROSVOT to a ROSVOT checkout containing inference/rosvot.py")
    python = os.environ.get("AUDIO2KAR_ROSVOT_PYTHON", sys.executable)
    out = folder / "rosvot"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run(
        [python, str(script), "-o", str(out), "-p", str(folder / "vocals.wav")],
        cwd=repo,
        env=env,
        check=True,
    )
    result = out / "midi" / "output.mid"
    if not result.exists():
        raise RuntimeError("ROSVOT finished without producing midi/output.mid")

    def fingerprint(path):
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    write_json(
        folder / "rosvot.json",
        {
            "engine": "ROSVOT",
            "audio_sha256": fingerprint(folder / "vocals.wav"),
            "midi_sha256": fingerprint(result),
        },
    )


def probe(mode):
    """Checks that the GPU gives the same results as the CPU, and faster."""
    import torch

    device = device_of(mode)
    available = torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()
    if not available:
        sys.exit("PyTorch did not find a GPU")
    name = torch.cuda.get_device_name(0) if device == "cuda" else "Apple GPU"
    print(f"    {name} | PyTorch {torch.__version__}", flush=True)
    torch.manual_seed(0)
    x = torch.randn(2, 8, 64, 512)
    net = torch.nn.Conv2d(8, 16, 3, padding=1)
    q = torch.randn(2, 8, 256, 64)

    def everything(x, net, q):
        c = torch.nn.functional.gelu(net(x))
        a = torch.nn.functional.scaled_dot_product_attention(q, q, q)
        f = torch.stft(x[0, :, 0], 256, window=torch.hann_window(256, device=x.device), return_complex=True).abs()
        return [t.float().cpu() for t in (c, a, f, torch.nn.functional.layer_norm(q, (64,)))]

    def stopwatch(m):
        float((m @ m).sum())
        start = time.time()
        for _ in range(5):
            m = m @ m / 45
        float(m.sum())  # waits for the GPU to finish
        return time.time() - start

    with torch.no_grad():
        right = everything(x, net, q)
        net.to(device)
        half = mode == "cuda"
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=half):
            done = everything(x.to(device), net, q.to(device))
        for a, b in zip(right, done):
            error = float((a - b).abs().max() / a.abs().max())
            if not error < (0.08 if half else 0.005):  # also catches NaN
                sys.exit(f"the GPU got the math wrong (difference of {error:.3f})")
        m = torch.randn(2000, 2000)
        cpu, gpu = stopwatch(m), stopwatch(m.to(device))
    print(f"    Same math: CPU {cpu:.2f} s, GPU {gpu:.2f} s.", flush=True)
    if gpu > cpu:
        sys.exit("the GPU works, but it is slower than the CPU")


def disable_half_precision():
    """For GPUs that cannot do half precision math."""
    import torch

    class FullPrecision(torch.autocast):
        def __init__(self, *args, **kw):
            kw["enabled"] = False
            super().__init__(*args, **kw)

    torch.autocast = FullPrecision


def main(args):
    if args[0] == "probe":
        return probe(args[1])
    step, audio, folder, mode = args
    if mode == "cuda32":
        disable_half_precision()
    steps = {"separate": separate, "instruments": instruments, "align": align, "realign": realign, "rosvot": rosvot}
    steps[step](Path(audio), Path(folder), device_of(mode))


if __name__ == "__main__":
    main(sys.argv[1:])
