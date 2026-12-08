# Keystroke Prediction from sEMG Signals

**UCLA ECE C247A — Neural Networks & Deep Learning | Fall 2026**  
**Authors:** Alex Li · Haichao Liang · Zewei Li · Xikai Lin

An experimental study of **wrist-based surface electromyography (sEMG) to text transcription**, comparing neural architectures, training augmentations, electrode availability, sampling rates, and language-model-assisted decoding. We explore not only how to reduce character error rate (CER), but also *which parts of the signal-to-text pipeline matter most*.

> **Main finding:** On the official single-subject split, adding a six-gram character language model to CTC beam search reduced **held-out test CER from 24.51% to 14.35%** using the *same frozen TDS CNN checkpoint*—a **41.4% relative error reduction** without retraining the neural network.

## The pipeline

```text
Two wristbands (16 electrodes each; 32 sEMG channels at 2 kHz)
                            │
                            ▼
             Windowing and signal processing
          (optional channel mask / downsampling)
                            │
                            ▼
               Log-spectrogram features
                            │
                            ▼
           Normalization + rotation-invariant MLP
                            │
                            ▼
                 Temporal neural encoder
          ┌─────────────────┼─────────────────┐
          ▼                 ▼                 ▼
        TDS CNN         BiLSTM + CTC     CNN + RNN/GRU
          └─────────────────┼─────────────────┘
                            ▼
                  Per-frame character logits
                            │
                            ▼
                         CTC decoding
                 ┌──────────┴──────────┐
                 ▼                     ▼
             Greedy CTC         Beam search + KenLM
                                       │
                                       ▼
                              Optional DistilGPT2
                                   rescoring
                 └──────────┬──────────┘
                            ▼
                    Predicted keystrokes
                            │
                            ▼
                  Character error rate (CER)
```

The neural models use **connectionist temporal classification (CTC)** to learn from unsegmented keystroke sequences. Evaluation uses `CER = (substitutions + deletions + insertions) / reference characters`; **lower is better**. Decoder comparisons in Part (f) reuse an existing trained neural network and are not additional architecture-training runs.

## Dataset and protocol

- **Dataset:** [emg2qwerty](https://github.com/facebookresearch/emg2qwerty), subject **#89335547**.
- **Inputs:** Two wristbands, 16 electrodes per wrist, sampled at **2,000 Hz** (except the controlled downsampling experiments).
- **Split:** 16 training sessions, 1 validation session, and 1 held-out test session, following the course-provided `single_user.yaml` split.
- **Selection:** Choose checkpoints and hyperparameters using **validation CER**; report test CER for the selected configuration.
- **Training:** Most runs use 40 epochs, Adam, and CTC loss. Experiment-specific settings differ, especially for channel ablation (batch size 4) and the sampling-rate study (three seeds).

Raw HDF5 recordings and large trained weights are not included in the main repository. Obtain the dataset through the course-provided access instructions and the official emg2qwerty project. The experiments were primarily executed on Google Cloud GPU VMs; notebooks, configuration files, and experiment outputs document the investigation.

## Experiments and results

### Part (a) · Neural architecture comparison

Three models were trained for **40 epochs** on the same subject split. The TDS CNN provides the strongest result among these configurations.

| Architecture | Parameters | Best validation CER | Test CER |
|:--|--:|--:|--:|
| **TDS CNN + CTC** | 5.3M | **22.42%** | **24.38%** |
| Bidirectional LSTM + CTC | 4.14M | 32.19% | 31.94% |
| CNN + bidirectional vanilla RNN + CTC | 3.8M | 49.65% | 39.64% |

**Interpretation:** Temporal convolution converged faster and better than the tested recurrent alternatives. The CNN+GRU used later in Part (e) is a **different architecture** and should not be confused with the vanilla-RNN hybrid above.

### Part (b) · Data augmentation ablation

Starting with TDS, we independently removed **SpecAugment**, **electrode-band rotation**, and **temporal-alignment jitter**, then removed all three together.

| Condition | Validation CER | Test CER |
|:--|--:|--:|
| Full augmentation | 23.02% | 24.12% |
| Without SpecAugment | 21.44% | 24.01% |
| Without band rotation | 21.40% | **23.17%** |
| Without temporal jitter | 23.48% | 25.09% |
| Without all three | 29.15% | **30.60%** |

**Interpretation:** Removing every augmentation harms generalization substantially (+6.48 percentage points in test CER); individual effects are smaller and depend on which other augmentations remain enabled. Some runs were resumed after CUDA issues, so small differences should be interpreted cautiously.

### Part (c) · Electrode channel ablation

We systematically selected equally spaced electrodes on both wrists and zero-masked the rest **before spectrogram extraction**, while preserving the network's input dimensions.

| Active electrodes | Test CER |
|--:|--:|
| 32 | 24.21% |
| **24** | **23.97%** |
| 20 | 28.57% |
| 16 | 30.91% |
| 12 | 40.18% |
| 8 | 100.00% |
| 4 | 100.00% |

**Interpretation:** A 25% reduction to **24 active channels** retained near-baseline performance in this run. Performance deteriorated sharply at very low counts. These are **signal-availability experiments**, not direct measurements of power consumption or inference-speed savings.

### Part (e) · Sampling rate and anti-aliasing

A **separate CNN + bidirectional GRU** model (5.6M parameters) was trained with anti-aliased input at different sampling rates, plus a 500 Hz unfiltered control. Values are **mean ± standard deviation over three seeds**.

| Sampling condition | Validation CER | Test CER |
|:--|--:|--:|
| 2 kHz | 16.42 ± 0.21% | 16.81 ± 0.38% |
| **1 kHz** | **15.52 ± 0.41%** | **15.94 ± 0.52%** |
| 500 Hz, filtered | 15.89 ± 0.40% | 16.61 ± 0.13% |
| 250 Hz, filtered | 20.49 ± 0.37% | 20.16 ± 1.21% |
| 500 Hz, unfiltered | 16.73 ± 0.48% | 17.47 ± 0.56% |

**Interpretation:** The **1 kHz** configuration achieved the best mean CER. **500 Hz** retained competitive accuracy at one-quarter of the original sample rate; excluding anti-alias filtering worsened test CER by 0.86 percentage points. Software resampling alone does not demonstrate physical hardware power savings.

### Part (f) · Language-model-assisted decoding

We froze a separately retrained TDS model and compared greedy CTC decoding, beam search, six-gram character-level **KenLM**, and **DistilGPT2** reranking of the top 10 beam hypotheses.

| Decoder | Validation CER | Test CER |
|:--|--:|--:|
| Greedy CTC | 23.99% | 24.51% |
| Beam search (no LM) | 23.00% | Not evaluated |
| **Beam + six-gram KenLM** | 16.90% | **14.35%** |
| Beam + KenLM + DistilGPT2 | **16.88%** | **14.35%** |

KenLM provided the largest decoding gain. DistilGPT2 improved validation CER by only about **0.02 percentage points** and did **not** improve test CER. A validation-only, reference-aware **oracle top-10 CER of 12.89%** suggests further headroom in candidate ranking; it is **not a deployable result**.

> **Comparison note:** Part (a), Part (b), Part (c), and Part (f) use distinct experimental checkpoints or controls. Compare values **within each experiment** rather than treating all rows across sections as one controlled leaderboard.

## Repository walkthrough

```text
.
├── Part_A_Architecture_Comparison/   # TDS baseline, BiLSTM, CNN–RNN comparison
├── Part_B_Data_Augmentation/         # Augmentation configurations, runs and findings
├── Part_C_Channel_Ablation/          # Electrode masking and channel-count experiments
├── Part_E_Sampling_Rate/            # CNN–GRU resampling, filtering and multi-seed runs
├── Part_F_Language_Model_Decoding/   # KenLM beam search and DistilGPT2 rescoring
├── final_project.pdf                # Original course assignment
└── README.md
```

**How to read the project:**

1. Start with **Part (a)** for the baseline, CTC training, architecture comparisons, and convergence plots.
2. Read **Parts (b) and (c)** to see how augmentation and available electrode signals affect the same model family.
3. Read **Part (e)** for a distinct CNN–GRU hybrid, rate-matched spectrogram processing, filtering, and three-seed uncertainty.
4. Finish with **Part (f)** to see how the output of a *frozen* neural model is decoded with beam search, character n-grams, and optional Transformer rescoring.

Each experiment directory contains its own available notebooks, source code, configurations, results, or explanatory notes; see the files within that directory for the corresponding implementation. Large model artifacts and the raw dataset may require separate access.

## Key takeaways and limitations

- **Architecture matters:** A stronger sequence model is not automatically better; our tested TDS encoder was easier to optimize than the recurrent alternatives in Part (a).
- **Robustness matters:** Removing multiple training augmentations together materially degraded held-out performance.
- **Sensing can be simplified:** 24 electrodes and filtered 500 Hz sampling were promising in their respective controlled studies; hardware savings remain to be measured.
- **Decoding matters:** Character-level language context produced the largest within-model accuracy gain without neural retraining.
- **Scope matters:** This is a **single-subject** study with one held-out session. Most experiments used one seed; some have different batch sizes, checkpoints, or training restarts. Results should not be generalized to unseen users without additional evaluation.

## Team contributions

| Contributor | Primary responsibility |
|:--|:--|
| **Alex Li** | Part (f): CTC beam search, KenLM decoding, DistilGPT2 rescoring and analysis |
| **Haichao Liang** | Part (b): augmentation experiments and robustness analysis |
| **Zewei Li** | Part (c): channel masks, electrode ablations and error analysis |
| **Xikai Lin** | Part (e): CNN–GRU sampling-rate and anti-aliasing experiments |

All members contributed to **Part (a)**, VM-based experimentation, interpretation, visualization, and the final report. ChatGPT and Claude were used as technical assistants for setup, code drafting, debugging, and LaTeX formatting; experimental design choices, execution, validation, and conclusions remained the team's responsibility.

## Acknowledgments and references

This course project builds on the **[emg2qwerty](https://github.com/facebookresearch/emg2qwerty)** dataset and baseline implementation and the instructor-provided **[course baseline repository](https://github.com/Calvin-Pang/emg2qwerty)**. Neural decoding uses CTC; Part (f) additionally employs [KenLM](https://github.com/kpu/kenlm) and pretrained DistilGPT2. See the final report for complete scholarly references and experiment-specific details.

**Research context:** UCLA ECE C247A, Fall 2026. This repository documents an academic experimental study, not a production typing interface or a validated general-purpose wearable system.
