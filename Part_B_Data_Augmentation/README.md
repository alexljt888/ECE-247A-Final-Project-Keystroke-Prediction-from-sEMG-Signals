# Part B: Data Augmentation

This folder holds the code for Part B. It trains the TDS baseline with each of the three default input augmentations removed (SpecAugment, band rotation, temporal alignment jitter), and once with all three removed. The full-augmentation reference is the Part A TDS run.

The files are changes to the [emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty) course repository. To use them, copy the `emg2qwerty/`, `config/` and `scripts/` folders into the root of that repository, overwriting existing files with the same names.

## Files

| Path | Content |
|---|---|
| `config/part_a.yaml` | Shared training settings (seed 1501, batch size 32, 40 epochs, CSV logger) |
| `config/transforms/no_specaug.yaml` | Training transforms without SpecAugment |
| `config/transforms/no_rotation.yaml` | Training transforms without band rotation |
| `config/transforms/no_temporal_jitter.yaml` | Training transforms without temporal alignment jitter |
| `config/transforms/no_input_augmentation.yaml` | Training transforms with all three augmentations removed |
| `emg2qwerty/train.py` | Optional `disable_cudnn` flag, CSV logger support, and a `results.json` written after testing |
| `emg2qwerty/metrics.py` | Insertion and deletion counts computed in the target-to-prediction direction |
| `emg2qwerty/lightning.py`, `emg2qwerty/modules.py` | Data loaders that also run with zero workers, and the recurrent models from Part A |
| `scripts/check_part_b.py` | Checks that each ablation changes only the training transforms |
| `scripts/run_part_b.py` | Runs the four ablations in sequence |
| `scripts/summarize_part_b.py` | Collects the results and plots validation CER per epoch |
| `results/` | Result table and validation curves |

Validation and test transforms are the same in every run. `no_input_augmentation` keeps the log spectrogram and the random window offsets of the data loader.

## Running

```
python scripts/check_part_b.py
python scripts/run_part_b.py
```

`--experiments no_specaug` runs a single ablation, and `--smoke` runs a two-batch check. A run that stops resumes from its last checkpoint when the script is started again. All runs use the TDS model, the 16/1/1 session split of subject 89335547, Adam with learning rate 0.001, a linear warmup and cosine schedule, and greedy CTC decoding. Each run is tested once, on the checkpoint with the lowest validation CER.

The `no_input_augmentation` run hit CUDA errors after epochs 3, 26, 29, 31 and 32 (zero-based) and was resumed from its last checkpoint each time. One restart used the CPU (`--cpu`) for a few minutes and was stopped before it finished an epoch, so every completed epoch ran on the GPU.

## Results

TDS character error rates (%), seed 1501. Substitution, insertion and deletion rates are on the validation set. The full numbers are in `results/results.csv`.

| Condition | Val CER | Test CER | Val sub. | Val ins. | Val del. |
|---|---|---|---|---|---|
| All augmentations (Part A) | 23.02 | 24.12 | 14.18 | 1.60 | 7.24 |
| No SpecAugment | 21.44 | 24.01 | 12.65 | 2.02 | 6.78 |
| No band rotation | 21.40 | 23.17 | 13.31 | 1.82 | 6.27 |
| No temporal jitter | 23.48 | 25.09 | 15.66 | 1.79 | 6.03 |
| No input augmentation | 29.15 | 30.60 | 15.13 | 3.30 | 10.72 |

`results/validation_cer.png` shows validation CER per epoch for all five runs, and `validation_cer_zoom.png` shows the same curves with the axis capped at 110%.
