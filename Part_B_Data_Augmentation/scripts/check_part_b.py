"""Check that ablations change only training input augmentation."""
from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

expected = {
    "no_specaug": ["ToTensor", "ForEach", "TemporalAlignmentJitter", "LogSpectrogram"],
    "no_rotation": ["ToTensor", "TemporalAlignmentJitter", "LogSpectrogram", "SpecAugment"],
    "no_temporal_jitter": ["ToTensor", "ForEach", "LogSpectrogram", "SpecAugment"],
    "no_input_augmentation": ["ToTensor", "LogSpectrogram"],
}
with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "config"),
                           version_base=None):
    base = compose(config_name="part_a")
    for name, targets in expected.items():
        cfg = compose(config_name="part_a", overrides=[f"transforms={name}"])
        assert [x._target_.split(".")[-1] for x in cfg.transforms.train] == targets
        for phase in ("val", "test"):
            assert OmegaConf.to_container(cfg.transforms[phase], resolve=True) == \
                OmegaConf.to_container(base.transforms[phase], resolve=True)
        for key in ("module", "optimizer", "lr_scheduler", "dataset", "datamodule",
                    "seed", "batch_size", "num_workers", "trainer", "decoder"):
            assert cfg[key] == base[key], (name, key)
        print(f"{name}: verified")
