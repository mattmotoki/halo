"""Check the packed Inkling 2 activation and measure two Mini SFT points on one H200.

From a Git checkout with the prototype applied and the Hopper 1.3.0 image set up:
    whitehalo shell --arch hopper --version 1.3.0 --gpus 0 --scratch "$HALO_SCRATCH" -- python -B -m scripts.opt_inkling_pilot
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import psutil

import halo
from halo.env import env_str
from halo.kernels import fused_glu
from scripts.benchmarks.reference.provenance import ensure_git_trusts_checkout, head_state

REPO = Path(__file__).resolve().parents[1]
BASE = "db5cca3f"
ROW = "inkling2-mini-sft-lora-1gpu"


def main() -> None:
    scratch = env_str("HALO_DATA_ROOT")
    if not scratch or Path(scratch).resolve().is_relative_to(REPO):
        raise SystemExit("Pass --scratch to whitehalo with a large persistent directory outside the checkout.")
    root = Path(scratch).resolve() / "inkling-pilot"
    ensure_git_trusts_checkout(REPO)
    print(f"halo.__file__ = {halo.__file__}\nfused_glu.__file__ = {fused_glu.__file__}", flush=True)
    package = REPO / "halo"
    if (
        Path(halo.__file__).resolve().parent != package
        or Path(fused_glu.__file__).resolve().parent != package / "kernels"
    ):
        raise SystemExit("Run from the mounted prototype checkout so Python imports its Halo.")
    if not hasattr(fused_glu.GluCombine, "softcapped_swiglu") or not fused_glu.fused_glu_enabled():
        raise SystemExit("Apply the Inkling 2 kernel diff and enable HALO_FUSED_GLU.")
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, "HEAD"], cwd=REPO, check=True)
    print(f"Git HEAD and working-tree digest = {json.dumps(head_state(REPO))}", flush=True)
    print(
        f"Available scratch {psutil.disk_usage(scratch).free / 2**30:.1f} GiB, "
        f"host RAM {psutil.virtual_memory().available / 2**30:.1f} GiB",
        flush=True,
    )
    subprocess.run(["nvidia-smi"], check=True)

    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}
    test = "tests/gpu/kernels/test_inkling2_softcapped_swiglu.py"
    subprocess.run(
        [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", test],
        cwd=REPO,
        env=env,
        check=True,
    )
    print(f"Reference result: {root / 'results' / ROW / 'result.json'}", flush=True)
    os.chdir(REPO)
    os.execve(
        sys.executable,
        [
            sys.executable,
            "scripts/benchmarks/reference/compare.py",
            "run",
            ROW,
            "--base",
            BASE,
            "--points",
            "1024x1,4096x1",
            "--root",
            str(root),
        ],
        env,
    )


if __name__ == "__main__":
    main()
