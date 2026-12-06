"""Sequential TDS augmentation ablations; stop on any failed experiment."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

EXPERIMENTS = ("no_specaug", "no_rotation", "no_temporal_jitter",
               "no_input_augmentation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--disable-cudnn", action="store_true")
    parser.add_argument("--cpu", action="store_true",
                        help="Continue on CPU when the CUDA runtime is unstable")
    parser.add_argument("--experiments", choices=EXPERIMENTS, nargs="+",
                        default=list(EXPERIMENTS))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.environ["TORCH_CUDNN_V8_API_DISABLED"] = "1"
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["HYDRA_FULL_ERROR"] = "1"
    if args.cpu:
        os.environ["OMP_NUM_THREADS"] = "8"
        os.environ["MKL_NUM_THREADS"] = "8"
    for experiment in args.experiments:
        run = root / "logs" / ("part_b_smoke" if args.smoke else "part_b") / experiment
        if not args.smoke and (run / "results.json").exists():
            print(f"Skipping completed experiment: {experiment}", flush=True)
            continue
        run.mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "emg2qwerty.train",
                   "--config-name=part_a", "model=tds_conv_ctc",
                   f"transforms={experiment}", f"hydra.run.dir={run.as_posix()}",
                   "hydra.job.chdir=True", "+trainer.enable_progress_bar=False"]
        if args.smoke:
            command += ["+trainer.fast_dev_run=2", "num_workers=0"]
        if args.disable_cudnn:
            command += ["+disable_cudnn=True"]
        if args.cpu:
            command += ["trainer.accelerator=cpu", "trainer.devices=1"]
        (run / "command.json").write_text(json.dumps(command, indent=2), encoding="utf-8")
        print(f"Starting {experiment}; log: {run / 'console.log'}", flush=True)
        with (run / "console.log").open("a", encoding="utf-8") as output:
            subprocess.run(command, cwd=root, stdout=output,
                           stderr=subprocess.STDOUT, check=True)
        print(f"Completed {experiment}", flush=True)
        if not args.smoke:
            subprocess.run([sys.executable, "scripts/summarize_part_b.py"],
                           cwd=root, check=True)


if __name__ == "__main__":
    main()
