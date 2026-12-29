"""Where the heavy steps run: finds a GPU, tests it and remembers the answer."""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import platformdirs
from filelock import FileLock, Timeout

from audio2kar.common import UserError, log

WORKER = Path(__file__).with_name("worker.py")
GPU_TIMEOUT = 45 * 60  # seconds; a GPU that hangs must not hold up a whole night of songs
AMD_INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
# Radeon model -> chip name, as AMD's PyTorch packages call it
AMD_CHIPS = [
    (r"RX 6(8|9)\d\d", "gfx1030"),
    (r"RX 67\d\d", "gfx1031"),
    (r"RX 6(5|6)\d\d", "gfx1032"),
    (r"RX 79\d\d", "gfx1100"),
    (r"RX 7(7|8)\d\d", "gfx1101"),
    (r"RX 7(6)\d\d", "gfx1102"),
    (r"RX 906\d", "gfx1200"),
    (r"RX 907\d", "gfx1201"),
]


def home():
    """Folder for the GPU settings and environment. AUDIO2KAR_HOME overrides it."""
    custom = os.environ.get("AUDIO2KAR_HOME")
    return Path(custom) if custom else Path(platformdirs.user_data_dir("audio2kar", appauthor=False))


def settings_file():
    return home() / "gpu.json"


@contextmanager
def one_at_a_time():
    """Makes a second audio2kar wait for the first.

    Besides fighting for the GPU, two of them compiling librosa's functions at once can damage numba's cache, and
    from then on every run crashes. That is why the cache is kept here, under the same lock.
    """
    home().mkdir(parents=True, exist_ok=True)
    os.environ["NUMBA_CACHE_DIR"] = str(home() / "numba-cache")
    lock = FileLock(home() / "running.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        log("Another audio2kar is running. Waiting for it to finish...")
        lock.acquire()
    try:
        yield
    finally:
        lock.release()


def devices():
    """The options to try, best first: (label, python, mode)."""
    options = []
    try:
        d = json.loads(settings_file().read_text(encoding="utf-8"))
        if d.get("mode") in ("cuda", "cuda32", "mps") and Path(d["python"]).exists():
            options.append(("GPU", d["python"], d["mode"]))
    except (OSError, ValueError, KeyError):
        pass
    return options + [("CPU", sys.executable, "cpu")]


def worker_command(python, *args):
    return [str(python), "-P", str(WORKER), *map(str, args)]


def worker_environment(mode):
    env = dict(os.environ, PYTHONUTF8="1")
    if mode.startswith("cuda"):
        env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "False"
    if mode == "mps":
        env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    return env


def run_step(step, audio, folder):
    """Runs a heavy step on the GPU or, if that fails, on the CPU. Returns whether it worked."""
    for label, python, mode in devices():
        log(f"    Using the {label}.")
        start = time.time()
        try:
            code = subprocess.run(
                worker_command(python, step, audio, folder, mode),
                env=worker_environment(mode),
                timeout=GPU_TIMEOUT if mode != "cpu" else None,
            ).returncode
        except subprocess.TimeoutExpired:
            code = "timed out"
        except OSError as e:
            code = e
        if code == 0:
            log(f"    Took {(time.time() - start) / 60:.1f} min.")
            return True
        log(f"    That did not work on the {label} ({code}).")
    return False


# ---------------------------------------------------------------- setup
def video_cards():
    """Names of the graphics cards, as the system reports them."""
    commands = {
        "Windows": ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"],
        "Linux": ["lspci"],
    }
    command = commands.get(platform.system())
    if not command:
        return []
    try:
        out = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    lines = [line.strip() for line in out.splitlines() if line.strip()]
    if platform.system() == "Linux":
        lines = [line for line in lines if re.search(r"VGA|3D controller|Display controller", line)]
    return lines


def amd_chip(names):
    for name in names:
        if re.search(r"AMD|Radeon", name, re.IGNORECASE):
            for pattern, chip in AMD_CHIPS:
                if re.search(pattern, name, re.IGNORECASE):
                    return chip
    return None


def passes(python, mode):
    log(f"Testing the GPU ({mode})...")
    try:
        command = worker_command(python, "probe", mode)
        return subprocess.run(command, env=worker_environment(mode), timeout=900).returncode == 0
    except (OSError, subprocess.TimeoutExpired) as e:
        log(f"    {e}")
        return False


def choose(python, modes):
    """Keeps the first mode that passes the test."""
    for mode in modes:
        if passes(python, mode):
            settings_file().parent.mkdir(parents=True, exist_ok=True)
            settings_file().write_text(json.dumps({"python": str(python), "mode": mode}), encoding="utf-8")
            log("The GPU passed the test and will be used.")
            return True
    return False


def python_of(environment):
    return environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def install_gpu_environment(torch_arguments):
    """A separate environment for the GPU version of PyTorch: if it fails, audio2kar itself still works."""
    uv = shutil.which("uv")
    if not uv:
        raise UserError("Setting up this GPU needs uv: https://docs.astral.sh/uv/getting-started/installation/")
    environment = home() / "gpu-env"
    python = python_of(environment)
    log(f"Installing the GPU version of PyTorch in {environment}. This downloads a few gigabytes.")
    if environment.exists():
        shutil.rmtree(environment)
    environment.parent.mkdir(parents=True, exist_ok=True)
    install = [uv, "pip", "install", "--python", str(python)]
    for command in (
        [uv, "venv", "--python", sys.executable, str(environment)],
        install + torch_arguments,
        install + ["demucs>=4.1", "dettato==2.0.1", "librosa>=0.11", "soundfile>=0.13"],
    ):
        if subprocess.run(command).returncode != 0:
            return None
    return python


def setup(chip=None):
    """Finds a GPU and gets it ready. Returns whether one will be used."""
    settings_file().unlink(missing_ok=True)
    if sys.platform == "darwin":
        if choose(sys.executable, ["mps"]):
            return True
    else:
        import torch

        if not chip and torch.cuda.is_available() and choose(sys.executable, ["cuda", "cuda32"]):
            return True
        cards = video_cards()
        log("Graphics cards found: " + ("; ".join(cards) or "none"))
        chip = chip or amd_chip(cards)
        arguments = None
        if chip:
            log(f"Trying AMD's preview of PyTorch for {chip}.")
            packages = [f"torch[device-{chip}]", f"torchvision[device-{chip}]", "torchaudio"]
            arguments = [*packages, "--index-url", AMD_INDEX, "--prerelease", "allow"]
        elif any(re.search(r"NVIDIA|GeForce|Quadro|RTX", c, re.IGNORECASE) for c in cards):
            arguments = ["torch", "torchaudio", "--torch-backend", "auto"]
        elif any(re.search(r"AMD|Radeon", c, re.IGNORECASE) for c in cards):
            log("I do not know the chip name of this Radeon. If you do, run: audio2kar setup --amd-chip gfx1030")
        if arguments:
            python = install_gpu_environment(arguments)
            if python and choose(python, ["cuda", "cuda32"]):
                return True
    log("No usable GPU: audio2kar will use the CPU. It works the same, only slower.")
    return False
