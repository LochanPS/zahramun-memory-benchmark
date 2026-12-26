"""The same pilot with stronger models on a free Colab GPU (Runtime > Change runtime type > T4). In one cell:
  !git clone -b claude/memory-threshold-pilot https://github.com/LochanPS/zahramun-memory-benchmark repo
  %cd repo
  !python memory_threshold/colab.py
Finished jobs are kept, so after a disconnect in the same session just run the last line again. Zip results/memory_threshold_gpu to take it home.
Same rules as PLAN.md, applied to the bigger models."""
import argparse, os, subprocess, sys
ap = argparse.ArgumentParser(); ap.add_argument("--main", default="Qwen/Qwen2.5-3B-Instruct"); ap.add_argument("--second", default="Qwen/Qwen3-1.7B")
ap.add_argument("--models", default="/content/models"); ap.add_argument("--out", default="results/memory_threshold_gpu"); ap.add_argument("--tiny", action="store_true"); a = ap.parse_args()
for m in (a.main, a.second):
    d = f"{a.models}/{m.split('/')[-1]}"
    if not os.path.exists(d):
        from huggingface_hub import snapshot_download
        snapshot_download(m, local_dir=d, allow_patterns=["*.json", "*.txt", "*.safetensors"])
os.makedirs(a.out, exist_ok=True)
for x in os.listdir(f"{a.out}/raw") if os.path.exists(f"{a.out}/raw") else []:   # left by an interrupted run
    if x.endswith((".lock", ".tmp")): os.remove(f"{a.out}/raw/{x}")
here = os.path.dirname(os.path.abspath(__file__))
subprocess.run([sys.executable, f"{here}/run.py", "--models", a.models, "--out", f"{a.out}/raw", "--main", a.main.split("/")[-1], "--second", a.second.split("/")[-1]] + ["--tiny"] * a.tiny, check=True)
subprocess.run([sys.executable, f"{here}/analyze.py", f"{a.out}/raw", a.out], check=True)
