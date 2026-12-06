import os
import sys
import re
import json
import time
import subprocess
from pathlib import Path
from datetime import datetime

import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch


# ==================================================
# 1. Experiment settings
# ==================================================

PROJECT_DIR = Path("E:/247a/emg2qwerty")
DATA_DIR = Path("E:/247a/89335547")
RESULTS_DIR = PROJECT_DIR / "results"

EPOCHS = 40
BATCH_SIZE = 4
NUM_WORKERS = 0
SEED = 1501

# Total electrode channels, including both wrists
CHANNELS = [20, 12]

# False: reuse the completed baseline
# True: retrain the 32-channel baseline
RETRAIN_BASELINE = False

# Skip experiments that have already finished
SKIP_COMPLETED = True

os.chdir(PROJECT_DIR)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HYDRA_FULL_ERROR"] = "1"
os.environ["PYTHONNOUSERSITE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["PYTHONIOENCODING"] = "utf-8"


# ==================================================
# 2. Existing baseline results
# ==================================================

BASELINE = {
    "channels": 32,
    "val_cer": 21.55516242980957,
    "val_der": 1.794417381286621,
    "val_ier": 5.16171932220459,
    "val_ser": 14.59902572631836,
    "val_loss": 0.7835656404495239,
    "test_cer": 24.20574951171875,
    "test_der": 2.6150853633880615,
    "test_ier": 4.344067573547363,
    "test_ser": 17.24659538269043,
    "test_loss": 0.8280820250511169,
    "epochs": 40,
    "batch_size": 4,
    "seed": 1501,
    "best_checkpoint": str(
        RESULTS_DIR
        / "baseline_ch32"
        / "checkpoints"
        / "epoch=38-step=37401.ckpt"
    ),
}


# ==================================================
# 3. Helper functions
# ==================================================

def get_run_dir(channels):
    if channels == 32:
        return RESULTS_DIR / "baseline_ch32"

    return RESULTS_DIR / f"ablation_ch{channels}"


def save_json(data, path):
    path.write_text(
        json.dumps(
            data,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def load_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


# ==================================================
# 4. Check environment and dataset
# ==================================================

def check_environment():

    print("=" * 70)
    print("ENVIRONMENT CHECK")
    print("=" * 70)

    print("Python:", sys.executable)
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    print("GPU:", torch.cuda.get_device_name(0))

    print(
        "VRAM:",
        round(
            torch.cuda.get_device_properties(0)
            .total_memory / 1024**3,
            2
        ),
        "GB"
    )

    assert PROJECT_DIR.exists()
    assert DATA_DIR.exists()

    config_path = (
        PROJECT_DIR
        / "config"
        / "transforms"
        / "channel_ablation.yaml"
    )

    if not config_path.exists():
        raise FileNotFoundError(config_path)

    from emg2qwerty.transforms import ChannelMask

    x = torch.ones(100, 2, 16)

    for channels in [32] + CHANNELS:

        mask = ChannelMask(
            channels_per_band=channels // 2
        )

        y = mask(x)

        active = (y[0] != 0).sum().item()

        assert active == channels
        assert y.shape == x.shape

        print(
            f"Channel mask {channels}: PASSED"
        )

    import yaml

    split_path = (
        PROJECT_DIR
        / "config"
        / "user"
        / "single_user.yaml"
    )

    with open(split_path, encoding="utf-8") as f:
        config = yaml.safe_load(f)

    for split in ["train", "val", "test"]:

        sessions = config["dataset"][split]

        missing = [
            session["session"]
            for session in sessions
            if not (
                DATA_DIR
                / (session["session"] + ".hdf5")
            ).exists()
        ]

        print(
            f"{split}: {len(sessions)} sessions"
        )

        if missing:
            raise FileNotFoundError(
                f"Missing {split} sessions: {missing}"
            )

    print("ALL CHECKS PASSED")
    print("=" * 70)


# ==================================================
# 5. Extract final metrics from training logs
# ==================================================

def extract_metrics(text, channels):

    # Only use the final evaluation dictionary
    start = text.rfind("'val_metrics'")

    if start == -1:
        raise RuntimeError(
            "Final evaluation results not found"
        )

    text = text[start:]

    result = {
        "channels": channels,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
    }

    for split in ["val", "test"]:

        for metric in [
            "CER",
            "DER",
            "IER",
            "SER",
            "loss"
        ]:

            key = f"{split}/{metric}"

            pattern = (
                rf"""['"]{re.escape(key)}['"]"""
                rf"""\s*:\s*([\d.eE+-]+)"""
            )

            matches = re.findall(
                pattern,
                text
            )

            if not matches:
                raise RuntimeError(
                    f"Missing metric: {key}"
                )

            result[
                f"{split}_{metric.lower()}"
            ] = float(matches[-1])

    # Read the checkpoint path from the final output
    checkpoint = re.findall(
        r"""['"]best_checkpoint['"]\s*:\s*['"](.*?)['"]""",
        text
    )

    result["best_checkpoint"] = (
        checkpoint[-1].replace("\\\\", "\\")
        if checkpoint else ""
    )

    return result


# ==================================================
# 6. Train, validate and test one experiment
# ==================================================

def run_experiment(channels):

    run_dir = get_run_dir(channels)
    run_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = run_dir / "metrics.json"
    log_path = run_dir / "console.log"

    if SKIP_COMPLETED and metrics_path.exists():

        result = load_json(metrics_path)

        expected = {
            "channels": channels,
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "seed": SEED,
        }

        if all(
            result.get(k) == v
            for k, v in expected.items()
        ) and all(
            k in result
            for k in ["val_cer", "test_cer"]
        ):

            print(
                f"Skipping completed experiment: "
                f"{channels} channels"
            )

            return result

    # Use the original teacher training entry point
    command = [
        sys.executable,
        "-m",
        "emg2qwerty.train",

        "user=single_user",
        "model=tds_conv_ctc",
        "decoder=ctc_greedy",

        f"dataset.root={DATA_DIR.as_posix()}",

        "trainer.accelerator=gpu",
        "trainer.devices=1",
        f"trainer.max_epochs={EPOCHS}",

        f"batch_size={BATCH_SIZE}",
        f"num_workers={NUM_WORKERS}",
        f"seed={SEED}",

        f"hydra.run.dir={run_dir.as_posix()}",
        "hydra.job.chdir=True",

        "train=True",
        "checkpoint=null",
    ]

    # Only modify the number of active electrodes
    if channels != 32:

        command.extend([
            "transforms=channel_ablation",
            f"channels_per_band={channels // 2}",
        ])

    else:

        command.append(
            "transforms=log_spectrogram"
        )

    settings = {
        "channels": channels,
        "channels_per_wrist": channels // 2,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "seed": SEED,
        "command": command,
        "start_time": datetime.now().isoformat(),
    }

    save_json(
        settings,
        run_dir / "experiment_config.json"
    )

    print("\n" + "=" * 70)
    print(f"TRAINING {channels} CHANNELS")
    print(f"Epochs: {EPOCHS}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Results: {run_dir}")
    print("=" * 70)

    start_time = time.perf_counter()

    with open(
        log_path,
        "w",
        encoding="utf-8"
    ) as log_file:

        process = subprocess.Popen(
            command,
            cwd=PROJECT_DIR,
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        try:

            for line in process.stdout:

                print(line, end="", flush=True)

                log_file.write(line)
                log_file.flush()

            return_code = process.wait()

        except KeyboardInterrupt:

            process.terminate()
            process.wait()

            raise

    if return_code != 0:
        raise RuntimeError(
            f"{channels}-channel experiment failed. "
            f"Check {log_path}"
        )

    elapsed = time.perf_counter() - start_time

    text = log_path.read_text(
        encoding="utf-8",
        errors="replace"
    )

    result = extract_metrics(
        text,
        channels
    )

    result["runtime_minutes"] = elapsed / 60
    result["completed_at"] = datetime.now().isoformat()

    save_json(
        result,
        metrics_path
    )

    print("\n" + "=" * 70)
    print(f"{channels} CHANNELS COMPLETED")

    print(
        f"Validation CER: "
        f"{result['val_cer']:.4f}%"
    )

    print(
        f"Test CER: "
        f"{result['test_cer']:.4f}%"
    )

    print(
        f"Runtime: "
        f"{elapsed / 60:.2f} minutes"
    )

    print("=" * 70)

    return result


# ==================================================
# 7. Collect and save all experiment results
# ==================================================

def summarize_results():

    rows = []

    for channels in [32, 24, 20, 16, 12, 8, 4]:

        metrics_path = (
            get_run_dir(channels)
            / "metrics.json"
        )

        if metrics_path.exists():

            rows.append(
                load_json(metrics_path)
            )

    if not rows:
        return

    df = pd.DataFrame(rows)

    df = df.sort_values(
        "channels",
        ascending=False
    )

    if 32 in df["channels"].values:

        baseline = df[
            df["channels"] == 32
        ].iloc[0]

        df["delta_val_cer"] = (
            df["val_cer"]
            - baseline["val_cer"]
        )

        df["delta_test_cer"] = (
            df["test_cer"]
            - baseline["test_cer"]
        )

        df["relative_test_cer_increase_pct"] = (
            df["delta_test_cer"]
            / baseline["test_cer"]
            * 100
        )

    df["channel_reduction_pct"] = (
        1 - df["channels"] / 32
    ) * 100

    csv_path = (
        RESULTS_DIR
        / "channel_ablation.csv"
    )

    df.to_csv(
        csv_path,
        index=False,
        float_format="%.6f"
    )

    print("\n" + "=" * 70)
    print("CURRENT EXPERIMENT RESULTS")
    print("=" * 70)

    columns = [
        "channels",
        "val_cer",
        "test_cer",
        "delta_val_cer",
        "delta_test_cer",
        "channel_reduction_pct",
    ]

    columns = [
        c for c in columns
        if c in df.columns
    ]

    print(
        df[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    plot_results(df)

    print("\nResults saved to:", csv_path)

    return df


# ==================================================
# 8. Generate comparison figures
# ==================================================

def plot_results(df):

    df = df.sort_values("channels")

    # Figure 1: Channel count vs CER
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        df["channels"],
        df["val_cer"],
        marker="o",
        linewidth=2,
        markersize=7,
        label="Validation CER"
    )

    ax.plot(
        df["channels"],
        df["test_cer"],
        marker="s",
        linewidth=2,
        markersize=7,
        label="Test CER"
    )

    for _, row in df.iterrows():

        ax.annotate(
            f"{row['test_cer']:.2f}%",
            (
                row["channels"],
                row["test_cer"]
            ),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    ax.set_xlabel(
        "Number of Electrode Channels"
    )

    ax.set_ylabel(
        "Character Error Rate (%)"
    )

    ax.set_title(
        "Effect of Electrode Channel Count on CER"
    )

    ax.set_xticks([4, 8, 12, 16, 20, 24, 32])
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "channel_ablation.png",
        dpi=300
    )

    fig.savefig(
        RESULTS_DIR / "channel_ablation.pdf"
    )

    plt.close(fig)

    # Figure 2: Test error decomposition
    fig, ax = plt.subplots(figsize=(8, 5))

    labels = df["channels"].astype(str)

    ax.bar(
        labels,
        df["test_ser"],
        label="Substitution"
    )

    ax.bar(
        labels,
        df["test_der"],
        bottom=df["test_ser"],
        label="Deletion"
    )

    ax.bar(
        labels,
        df["test_ier"],
        bottom=(
            df["test_ser"]
            + df["test_der"]
        ),
        label="Insertion"
    )

    ax.set_xlabel(
        "Number of Electrode Channels"
    )

    ax.set_ylabel(
        "Error Rate (%)"
    )

    ax.set_title(
        "Test CER Error Decomposition"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "error_breakdown.png",
        dpi=300
    )

    fig.savefig(
        RESULTS_DIR / "error_breakdown.pdf"
    )

    plt.close(fig)

    # Figure 3: CER degradation relative to baseline
    if "delta_test_cer" in df.columns:

        fig, ax = plt.subplots(figsize=(8, 5))

        ax.bar(
            labels,
            df["delta_test_cer"]
        )

        ax.axhline(
            0,
            linestyle="--",
            linewidth=1
        )

        ax.set_xlabel(
            "Number of Electrode Channels"
        )

        ax.set_ylabel(
            "Test CER Increase (Percentage Points)"
        )

        ax.set_title(
            "Performance Degradation vs 32-Channel Baseline"
        )

        ax.grid(axis="y", alpha=0.25)

        fig.tight_layout()

        fig.savefig(
            RESULTS_DIR / "cer_degradation.png",
            dpi=300
        )

        fig.savefig(
            RESULTS_DIR / "cer_degradation.pdf"
        )

        plt.close(fig)


# ==================================================
# 9. Main experiment pipeline
# ==================================================

def main():

    check_environment()

    total_start = time.perf_counter()

    if RETRAIN_BASELINE:

        run_experiment(32)

    else:

        baseline_dir = get_run_dir(32)

        baseline_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        baseline_path = (
            baseline_dir
            / "metrics.json"
        )

        if not baseline_path.exists():

            save_json(
                BASELINE,
                baseline_path
            )

        print(
            "Using existing 32-channel baseline"
        )

    summarize_results()

    # Train each ablation model sequentially
    for channels in CHANNELS:

        run_experiment(channels)

        # Update results after each experiment
        summarize_results()

    total_minutes = (
        time.perf_counter() - total_start
    ) / 60

    print("\n" + "=" * 70)
    print("ALL EXPERIMENTS COMPLETED")
    print(
        f"Total runtime: "
        f"{total_minutes:.2f} minutes"
    )
    print("Results directory:", RESULTS_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()