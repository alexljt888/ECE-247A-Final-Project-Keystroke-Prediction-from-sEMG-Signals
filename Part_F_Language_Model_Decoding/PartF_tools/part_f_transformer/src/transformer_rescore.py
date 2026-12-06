"""Validation-only DistilGPT2 rescoring of CTC beam candidates."""

import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM

ROOT = Path("part_f_transformer")
INPUT = ROOT / "results/val_nbest.json"
MODEL_DIR = ROOT / "pretrained/distilgpt2"
RESULT_DIR = ROOT / "results"

WEIGHTS = [0, 0.25, 0.5, 1.0, 2.0, 4.0]
BATCH_SIZE = 32

data = json.loads(INPUT.read_text())
assert len(data) == 212
assert all(x["reference"] is not None and x["candidates"] for x in data)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_DIR, local_files_only=True
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR, local_files_only=True
).to(device).eval()

# Score each unique transcription just once.
texts = list(dict.fromkeys(
    c["text"] for x in data for c in x["candidates"]
))
scores = {}

print("Unique candidate texts:", len(texts))

with torch.inference_mode():
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start + BATCH_SIZE]

        sequences = [
            [tokenizer.eos_token_id] +
            tokenizer.encode(t, add_special_tokens=False)
            for t in batch
        ]
        max_len = max(len(s) for s in sequences)

        ids = torch.full(
            (len(batch), max_len),
            tokenizer.eos_token_id,
            dtype=torch.long,
            device=device
        )
        mask = torch.zeros_like(ids)

        for i, sequence in enumerate(sequences):
            ids[i, :len(sequence)] = torch.tensor(
                sequence, device=device
            )
            mask[i, :len(sequence)] = 1

        logits = model(
            input_ids=ids,
            attention_mask=mask
        ).logits[:, :-1, :]

        targets = ids[:, 1:]
        valid = mask[:, 1:]

        log_probs = F.log_softmax(logits, dim=-1)
        token_scores = log_probs.gather(
            -1, targets.unsqueeze(-1)
        ).squeeze(-1)

        totals = (token_scores * valid).sum(dim=1)
        counts = valid.sum(dim=1)

        for text, total, count in zip(
            batch, totals.tolist(), counts.tolist()
        ):
            # Do not reward empty strings simply for having no tokens.
            scores[text] = total / count if count else -10.0

        print(
            f"Scored {min(start + BATCH_SIZE, len(texts))}"
            f"/{len(texts)}",
            flush=True
        )


def distance(a, b):
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(
                current[-1] + 1,
                previous[j] + 1,
                previous[j - 1] + (ca != cb)
            ))
        previous = current
    return previous[-1]


total_chars = sum(len(x["reference"]) for x in data)
assert total_chars > 0

# Cache LM scores and standardize them within each candidate list.
for sample in data:
    candidates = sample["candidates"]
    lm = [scores[c["text"]] for c in candidates]

    mean = sum(lm) / len(lm)
    variance = sum((s - mean)**2 for s in lm) / len(lm)
    std = max(variance**0.5, 1e-6)

    for candidate, raw in zip(candidates, lm):
        candidate["transformer_score"] = raw
        candidate["normalized_transformer_score"] = (
            raw - mean
        ) / std


def evaluate(weight):
    errors = 0

    for sample in data:
        selected = max(
            sample["candidates"],
            key=lambda c: (
                c["beam_score"] +
                weight * c["normalized_transformer_score"]
            )
        )
        errors += distance(
            sample["reference"], selected["text"]
        )

    return 100 * errors / total_chars


rows = [
    {"weight": w, "validation_cer": evaluate(w)}
    for w in WEIGHTS
]

baseline = rows[0]["validation_cer"]
assert abs(baseline - 16.90296936) < 0.05, (
    f"Beam baseline mismatch: {baseline}"
)

best = min(rows, key=lambda r: r["validation_cer"])

RESULT_DIR.mkdir(parents=True, exist_ok=True)

with (RESULT_DIR / "transformer_weight_sweep.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=["weight", "validation_cer"]
    )
    writer.writeheader()
    writer.writerows(rows)

(RESULT_DIR / "val_nbest_scored.json").write_text(
    json.dumps(data, indent=2, ensure_ascii=False)
)

(RESULT_DIR / "transformer_selection.json").write_text(
    json.dumps({
        "model": "distilgpt2",
        "weights_tested": WEIGHTS,
        "normalization": "within-sample z-score",
        "baseline_validation_cer": baseline,
        "selected_weight": best["weight"],
        "selected_validation_cer": best["validation_cer"]
    }, indent=2)
)

print("\n=== TRANSFORMER RESCORING RESULTS ===")
for row in rows:
    print(
        f"Weight {row['weight']:>4}: "
        f"validation CER = {row['validation_cer']:.3f}%"
    )

print("\nBest weight:", best["weight"])
print("Best validation CER:", round(best["validation_cer"], 3), "%")
print("Baseline CER:", round(baseline, 3), "%")
print("Improvement:", round(
    baseline - best["validation_cer"], 3
), "percentage points")
print("\nResults saved successfully.")
