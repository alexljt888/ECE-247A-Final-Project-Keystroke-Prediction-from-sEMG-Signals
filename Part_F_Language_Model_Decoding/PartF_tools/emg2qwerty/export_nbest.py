"""Export validation beam candidates without changing model weights."""

import atexit
import json
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from emg2qwerty import utils
from emg2qwerty.data import LabelData
from emg2qwerty.decoder import CTCBeamDecoder
from emg2qwerty.metrics import CharacterErrorRates

OUTPUT = Path("part_f_transformer/results/val_nbest.json")
records = []

# Preserve the exact decoder and metric behavior.
original_update = CharacterErrorRates.update


def capture_decode_batch(self, emissions, emission_lengths):
    predictions = []

    for i, length in enumerate(emission_lengths):
        self.reset()
        result = self.decode(
            emissions=emissions[:int(length), i],
            timestamps=np.arange(int(length)),
        )
        predictions.append(result)

        candidates = []
        for state in self.beam[:10]:
            candidates.append({
                "text": LabelData.from_labels(
                labels=state.decoding,
                timestamps=state.timestamps,
                _charset=self._charset,
            ).text,
                "labels": [int(x) for x in state.decoding],
                "beam_score": float(state.p_total),
            })

        records.append({
            "reference": None,
            "original_prediction": result.text,
            "candidates": candidates,
        })

    return predictions


reference_index = 0


def capture_update(self, prediction, target):
    global reference_index
    if reference_index < len(records):
        records[reference_index]["reference"] = target.text
        reference_index += 1

    return original_update(self, prediction, target)


def save_results():
    if not records or reference_index != len(records):
        print("Extraction incomplete; JSON not saved.")
        return
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(records, indent=2, ensure_ascii=False)
    )
    print(f"\nSaved {len(records)} validation samples to {OUTPUT}")
    print(f"References recorded: {reference_index}")
    print(f"File size: {OUTPUT.stat().st_size / 1e6:.2f} MB")


CTCBeamDecoder.decode_batch = capture_decode_batch
CharacterErrorRates.update = capture_update
atexit.register(save_results)

if not OmegaConf.has_resolver("cpus_per_task"):
    OmegaConf.register_new_resolver(
        "cpus_per_task", utils.cpus_per_task
    )

from emg2qwerty.validate_only import main

if __name__ == "__main__":
    main()
