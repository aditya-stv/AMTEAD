"""
Assemble a self-contained, Docker-ready web service folder for the AMTEAD console:

    ../amtead-webapp/
        app.py, Dockerfile, requirements.txt, README.md, .dockerignore
        amtead/     (the detector package, Python sources only)
        model/  (released detector: config.json, LOF.npz, SeqAE.pt; no pickled code)
        simulator/  (server, engine, static UI, playback package)

The folder can be pushed as-is to Hugging Face Spaces, Render, Railway, Fly.io, Google Cloud Run, or any
VPS with Docker.

    python simulator/build_package.py     # once, needs the CICEV2023 dataset
    python simulator/make_deploy_bundle.py
"""

import shutil
from pathlib import Path

SIM = Path(__file__).resolve().parent
ROOT = SIM.parent
OUT = ROOT / "amtead-webapp"

SIM_FILES = ["server.py", "engine.py", "data_manager.py", "core.py", "data/cicev_package.pkl"]
MODEL_FILES = ["config.json", "LOF.npz", "SeqAE.pt"]

# LOF is refit from its stored reference points at load: pin the library versions the package was
# built with so live scores match the offline evaluation exactly.
REQUIREMENTS = """\
torch==2.8.0
numpy==1.26.4
scipy==1.17.0
scikit-learn==1.8.0
fastapi
uvicorn[standard]
"""

# Entry point for a free Hugging Face *Gradio* Space (also runnable anywhere
# with `python app.py`). HF runs this file and serves whatever listens on 7860.
APP_PY = '''\
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "simulator"))

# Hugging Face ZeroGPU hardware requires the `spaces` package (imported before
# torch) and at least one @spaces.GPU function. AMTEAD inference runs on CPU
# (a few ms per window), so this placeholder is declared but never called.
try:
    import spaces

    @spaces.GPU
    def _zerogpu_placeholder():
        return True
except ImportError:  # not on a ZeroGPU Space
    spaces = None


def _zerogpu_startup():
    """Report the GPU function to the platform. Normally done inside gradio's
    launch(); we serve FastAPI with uvicorn directly, so trigger it here."""
    if spaces is None:
        return
    from spaces import zero
    startup = getattr(zero, "startup", None)  # only defined on ZeroGPU hardware
    if startup is not None:
        startup()

import uvicorn
from server import app  # AMTEAD FastAPI app: console at "/", WebSocket at /ws/telemetry

try:  # small Gradio page at /gradio so the Gradio SDK runtime is satisfied
    import gradio as gr
    with gr.Blocks(title="AMTEAD") as about:
        gr.Markdown("## AMTEAD EVCI Security Console\\n\\nThe live console is at the [root URL](/).")
    app = gr.mount_gradio_app(app, about, path="/gradio")
except Exception as exc:  # gradio not installed (Docker/VPS): serve the console only
    print(f"[app] Gradio page not mounted: {exc}")

if __name__ == "__main__":
    # On Hugging Face Spaces the app must listen on 7860 (PORT there belongs to the platform proxy).
    if os.environ.get("SPACE_ID"):
        port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    else:
        port = int(os.environ.get("PORT", "7860"))
    _zerogpu_startup()
    uvicorn.run(app, host="0.0.0.0", port=port, workers=1)
'''

DOCKERFILE = """\
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PORT=7860
RUN useradd -m -u 1000 app
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=app:app amtead ./amtead
COPY --chown=app:app model ./model
COPY --chown=app:app simulator ./simulator

USER app
WORKDIR /app/simulator
EXPOSE 7860
# One worker on purpose: the simulation session is shared in-process state.
CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
"""

README = """\
---
title: AMTEAD EVCI Security Console
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 5.9.1
python_version: "3.12"
app_file: app.py
pinned: false
---

# AMTEAD EVCI Security Console

Label-free DDoS detection on hardware performance counters for EV charging authentication. The console
replays the released AMTEAD detector (LOF + two-sided sequence autoencoder, per-host split-conformal
thresholds at alpha = 1 %, CUSUM alarm, five admission tiers) live on the 5,823 held-out CICEV2023 test
windows of the rotated-blocked protocol, and checks every live decision against the offline evaluation.

On these windows the detector reaches AUROC 0.910 at 0.63 % false-positive rate. It does not keep that
false-alarm rate under regime change (4.2 % on unseen attack types, 12.9 % under benign traffic surges,
9.4 % on new hosts). Code, paper and full results: https://github.com/aditya-stv/AMTEAD

Run locally without Docker:

    pip install -r requirements.txt
    python app.py

Run locally with Docker:

    docker build -t amtead .
    docker run -p 7860:7860 amtead

then open http://localhost:7860
"""

DOCKERIGNORE = "**/__pycache__\n**/*.pyc\n.git\n"


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    for rel in SIM_FILES:
        dst = OUT / "simulator" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SIM / rel, dst)
    shutil.copytree(SIM / "static", OUT / "simulator" / "static")
    shutil.copytree(ROOT / "amtead", OUT / "amtead", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (OUT / "model").mkdir(parents=True)
    for rel in MODEL_FILES:
        shutil.copy2(ROOT / "model" / rel, OUT / "model" / rel)
    (OUT / "requirements.txt").write_text(REQUIREMENTS)
    (OUT / "Dockerfile").write_text(DOCKERFILE)
    (OUT / "app.py").write_text(APP_PY, encoding="utf-8")
    (OUT / "README.md").write_text(README, encoding="utf-8")
    (OUT / ".dockerignore").write_text(DOCKERIGNORE)
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"Bundle written to {OUT} ({size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
