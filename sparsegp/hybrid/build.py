# Copyright 2026 DeepBeepMeep. Licensed under Apache-2.0 (see LICENSE).
"""Build portable hybrid images from the source distribution using CUDA 13.1 (SM120a or SM121a)."""
from pathlib import Path
import argparse
import subprocess

HERE = Path(__file__).resolve().parent


def build(arch, unit):
    output = HERE / f"{unit}_{arch}.cubin"
    subprocess.run(["nvcc", "-std=c++17", "-O3", "--cubin", "-arch=" + arch, str(HERE / (unit + ".cu")), "-o", str(output)],
                   cwd=HERE, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("sm_120a", "sm_121a"), default="sm_120a")
    parser.add_argument("units", nargs="*")
    args = parser.parse_args()
    for unit in args.units or ("packing", "dense"):
        if unit not in ("packing", "dense"):
            parser.error("Unknown translation unit")
        build(args.arch, unit)

