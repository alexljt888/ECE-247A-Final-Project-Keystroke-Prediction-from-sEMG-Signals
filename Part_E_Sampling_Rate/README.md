# Part E: Sampling Rate

This folder holds the code for Part E. It trains a CNN+GRU model on sEMG resampled to 1 kHz, 500 Hz, and 250 Hz, plus a 500 Hz control without an anti-aliasing filter. Every condition is run with three seeds.

The files are changes to the [emg2qwerty](https://github.com/Calvin-Pang/emg2qwerty) course repository. To use them, copy the `emg2qwerty/` and `config/` folders into the root of that repository, overwriting existing files with the same names.

## Files

| Path | Content |
|---|---|
| `emg2qwerty/transforms.py` | `Resample` transform (windowed-sinc anti-aliasing via torchaudio, or plain decimation when `anti_alias=False`) |
| `emg2qwerty/lightning.py` | `RNNCTCModule` (GRU/LSTM) and `CNNRNNCTCModule` (CNN+GRU) |
| `emg2qwerty/modules.py` | `RecurrentEncoder` (bidirectional GRU/LSTM with packed sequences) |
| `emg2qwerty/metrics.py` | Insertion and deletion counts computed in the target-to-prediction direction |
| `emg2qwerty/decoder.py` | `kenlm` import made optional, so greedy decoding runs without it |
| `config/model/cnn_gru_ctc.yaml` | CNN+GRU: 2 TDS blocks (kernel 32), 2-layer BiGRU with 256 units, 5.6M parameters |
| `config/model/gru_ctc.yaml` | BiGRU model |
| `config/transforms/log_spectrogram_*.yaml` | Resample, spectrogram, and SpecAugment settings for each sampling rate |
| `scripts/*.ps1` | The run queues used for all training runs |
| `results/` | Per-run and per-condition results, figures, and the scripts that produce them |

## Spectrogram settings

The STFT size and hop scale with the sampling rate, so every condition has a 32 ms window, 125 Hz frames, and 31.25 Hz bin spacing.

| Rate | Config | STFT size / hop | Bins | `module.in_features` |
|---|---|---|---|---|
| 2 kHz | `log_spectrogram` (default) | 64 / 16 | 33 | 528 |
| 1 kHz | `log_spectrogram_1khz` | 32 / 8 | 17 | 272 |
| 500 Hz | `log_spectrogram_500hz` | 16 / 4 | 9 | 144 |
| 250 Hz | `log_spectrogram_250hz` | 8 / 2 | 5 | 80 |
| 500 Hz, no filter | `log_spectrogram_500hz_alias` | 16 / 4 | 9 | 144 |

## Running

Pass `module.in_features` on the command line, because the model config is loaded after the transforms config. The command below trains the 500 Hz condition.

```
python -m emg2qwerty.train user=single_user model=cnn_gru_ctc transforms=log_spectrogram_500hz module.in_features=144 trainer.max_epochs=40 trainer.accelerator=gpu trainer.devices=1 seed=1501
```

The runs used seeds 1501, 1502, and 1503. Each run took 40 to 60 minutes on an RTX 4060 Laptop GPU.

## Results

CNN+GRU character error rates (%), mean ± standard deviation over three seeds. The full numbers are in `results/summary.csv` and `results/runs.csv`.

| Condition | Val CER | Test CER |
|---|---|---|
| 2 kHz | 16.42 ± 0.21 | 16.81 ± 0.38 |
| 1 kHz | 15.52 ± 0.41 | 15.94 ± 0.52 |
| 500 Hz | 15.89 ± 0.40 | 16.61 ± 0.13 |
| 250 Hz | 20.49 ± 0.37 | 20.16 ± 1.21 |
| 500 Hz, no anti-aliasing filter | 16.73 ± 0.48 | 17.47 ± 0.56 |

`results/collect_results.py` reads the training logs (`*_40ep.log`, kept locally because of their size) and writes `runs.csv`. `summarize.py` groups the seeds into `summary.csv`, and `make_figures.py` draws the figures.
