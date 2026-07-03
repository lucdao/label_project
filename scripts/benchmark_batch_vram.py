#!/usr/bin/env python3
import argparse
import subprocess
import threading
import time
from pathlib import Path

from label_dataset import main as label_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark batch sizes and sample GPU VRAM.")
    parser.add_argument("--batch-sizes", default="1,4,8,16")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--gpu-index", type=int, default=1)
    parser.add_argument("--output-root", default="/mnt/data/label_project/data/benchmarks")
    parser.add_argument("--prompt", action="append", default=["car", "truck", "van", "bus"])
    return parser.parse_args()


def sample_gpu(stop: threading.Event, gpu_index: int, samples: list[tuple[float, int, int]]) -> None:
    while not stop.is_set():
        result = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu_index}",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        memory, util = [int(value.strip()) for value in result.stdout.strip().split(",")]
        samples.append((time.time(), memory, util))
        stop.wait(1.0)


def run_label(batch_size: int, limit: int, output_dir: Path, prompts: list[str]) -> int:
    import sys

    old_argv = sys.argv
    sys.argv = [
        "label_dataset.py",
        "--limit",
        str(limit),
        "--batch-size",
        str(batch_size),
        "--output-dir",
        str(output_dir),
        "--force",
    ]
    for prompt in prompts:
        sys.argv.extend(["--prompt", prompt])
    try:
        return label_main()
    finally:
        sys.argv = old_argv


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    batch_sizes = [int(item.strip()) for item in args.batch_sizes.split(",") if item.strip()]

    print("batch_size,limit,elapsed_seconds,peak_vram_mib,idle_vram_mib,peak_util_percent,output_dir")
    for batch_size in batch_sizes:
        output_dir = output_root / f"batch_{batch_size}"
        samples: list[tuple[float, int, int]] = []
        stop = threading.Event()
        sampler = threading.Thread(target=sample_gpu, args=(stop, args.gpu_index, samples), daemon=True)
        sampler.start()
        time.sleep(2.0)
        start = time.monotonic()
        code = run_label(batch_size, args.limit, output_dir, args.prompt)
        elapsed = time.monotonic() - start
        stop.set()
        sampler.join(timeout=2.0)
        if code != 0:
            raise SystemExit(code)
        idle = samples[0][1] if samples else 0
        peak_memory = max((sample[1] for sample in samples), default=0)
        peak_util = max((sample[2] for sample in samples), default=0)
        print(f"{batch_size},{args.limit},{elapsed:.2f},{peak_memory},{idle},{peak_util},{output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
