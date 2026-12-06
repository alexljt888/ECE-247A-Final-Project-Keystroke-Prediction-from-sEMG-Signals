# Part C: Channel Ablation

This folder contains the code and results for Part C. It investigates how the number of active sEMG electrode channels affects keystroke decoding performance and how many electrodes are needed to maintain near-baseline accuracy.

The experiments use the TDS convolutional model with CTC loss and greedy decoding from the [emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty) course repository. Seven configurations are evaluated: 32, 24, 20, 16, 12, 8, and 4 active channels. Each configuration is trained independently with the same random seed, dataset splits, model capacity, and training budget.

## Files

| Path | Content |
|---|---|
| `emg2qwerty/transforms.py` | `ChannelMask` transform that retains a fixed subset of electrodes on each wrist and masks the remaining channels to zero |
| `emg2qwerty/lightning.py` | TDS-CTC training module and DataLoader compatibility changes for Windows |
| `emg2qwerty/decoder.py` | Optional `kenlm` import to support greedy decoding without KenLM |
| `config/transforms/channel_ablation.yaml` | Channel masking and spectrogram preprocessing configuration |
| `config/model/tds_conv_ctc.yaml` | Original TDS-CTC model configuration |
| `config/user/single_user.yaml` | Single-subject training, validation, and test splits |
| `run_all_ablation.py` | Sequential training, validation, testing, metric collection, and figure generation |
| `results/` | Per-run metrics, aggregated results, and comparison figures |

## Channel settings

The original sEMG input contains 16 electrodes per wrist (32 channels in total), sampled at 2 kHz. For each ablation condition, an equal number of approximately evenly spaced electrode indices is retained on each wrist. The remaining channels are set to zero before spectrogram extraction and training-time augmentation. Band rotation augmentation is retained, so active signal positions may shift during training.

The input tensor dimensions and model parameter count remain unchanged. This isolates the effect of reducing available electrode signals without changing the network architecture.

| Total active channels | Channels per wrist | Retained electrode indices (per wrist, zero-based) | Channel reduction |
|---:|---:|---|---:|
| 32 (baseline) | 16 | 0–15 | 0% |
| 24 | 12 | 0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14 | 25% |
| 20 | 10 | 0, 1, 3, 4, 6, 8, 9, 11, 12, 14 | 37.5% |
| 16 | 8 | 0, 2, 4, 6, 8, 10, 12, 14 | 50% |
| 12 | 6 | 0, 2, 5, 8, 10, 13 | 62.5% |
| 8 | 4 | 0, 4, 8, 12 | 75% |
| 4 | 2 | 0, 8 | 87.5% |

## Running

Install the course repository dependencies in a CUDA-enabled Python environment and prepare the single-subject HDF5 dataset. Run the following commands from the Part C project directory (or the course repository root containing the Part C changes). Replace `/path/to/dataset` with the directory containing the HDF5 sessions.

The full-channel baseline is trained using the original spectrogram configuration:

```bash
python -m emg2qwerty.train user=single_user model=tds_conv_ctc decoder=ctc_greedy dataset.root=/path/to/dataset trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1 batch_size=4 num_workers=0 seed=1501 hydra.run.dir=results/baseline_ch32 hydra.job.chdir=True
```

The command below trains the 24-channel condition (12 electrodes per wrist):

```bash
python -m emg2qwerty.train user=single_user model=tds_conv_ctc decoder=ctc_greedy transforms=channel_ablation channels_per_band=12 dataset.root=/path/to/dataset trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1 batch_size=4 num_workers=0 seed=1501 hydra.run.dir=results/ablation_ch24 hydra.job.chdir=True
```

To run the automated experiment queue, update `PROJECT_DIR` and `DATA_DIR` in `run_all_ablation.py` to match the local environment. Set `CHANNELS = [24, 20, 16, 12, 8, 4]` to queue all ablation conditions. The current script reuses the recorded baseline by default; set `RETRAIN_BASELINE = True` to train it in a fresh results directory.

```bash
python run_all_ablation.py
```

The runs used 40 epochs, a batch size of 4, seed 1501, and an NVIDIA RTX 3060 Laptop GPU (6 GB). The best checkpoint was selected by validation CER and evaluated on the held-out test set. The six ablation runs took approximately 288 minutes in total, excluding the original baseline training.

## Results

Character error rates (CER, %) for the TDS-CTC model. Each condition uses one seed; the reported values are individual runs, not averages across multiple seeds. Lower CER is better.

| Active channels | Val CER (%) | Test CER (%) | Test CER change (pp) |
|---:|---:|---:|---:|
| 32 (baseline) | 21.56 | 24.21 | 0.00 |
| **24** | **22.40** | **23.97** | **−0.24** |
| 20 | 24.97 | 28.57 | +4.37 |
| 16 | 29.69 | 30.91 | +6.70 |
| 12 | 40.87 | 40.18 | +15.97 |
| 8 | 100.00 | 100.00 | +75.79 |
| 4 | 100.00 | 100.00 | +75.79 |

![Channel count versus CER](results/channel_ablation.png)

The complete numerical results are stored in `results/channel_ablation.csv`, with per-run metrics in `results/baseline_ch32/metrics.json` and `results/ablation_ch*/metrics.json`. The experiment script also generates `error_breakdown.png` and `cer_degradation.png` (and PDF versions).

## Key findings

- **Channel redundancy:** Reducing the electrode count from 32 to 24 removes 25% of the channels while maintaining comparable decoding performance. Validation CER increases by only 0.84 percentage points, and test CER changes from 24.21% to 23.97%.
- **Nonlinear performance degradation:** Further reductions to 20, 16, and 12 channels increase test CER to 28.57%, 30.91%, and 40.18%, respectively. The largest observed degradation occurs between 12 and 8 channels (+59.82 percentage points).
- **Low-channel decoding failure:** Both the 8- and 4-channel models reach 100% validation and test CER. Their error profiles are consistent with empty-sequence decoding under the original prediction-to-target edit-operation convention, suggesting possible CTC blank collapse. Direct inspection of decoded sequences is needed to confirm the mechanism.
- **Minimum channel requirement:** Using a tolerance of 3 percentage points above baseline validation CER, 24 channels is the smallest tested configuration that maintains near-baseline performance.

## Limitations

The experiments use a single subject, one random seed, and one electrode selection pattern per condition. Consequently, the slight test CER improvement at 24 channels should not be interpreted as statistically significant. Masking also preserves the original model capacity and computational cost rather than physically reducing the input dimensionality. The low-channel failures may reflect information loss, optimization difficulty, or both; additional experiments are needed to separate these effects.
