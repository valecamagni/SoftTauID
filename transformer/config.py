import json
from pathlib import Path


def get_config(config_path=None):
    """Model and training parameters; data paths are supplied on the command line."""
    config = {
        "num_heads": 8,
        "num_layers": 1,
        "embed_dim": [128, 512, 128],
        "feature_size": 10,
        "num_classes": 1,
        "batch_size": 512,
        "epochs": 200,
        "RL_patience": 10,
        "ES_patience": 15,
        "max_seq_len": 16,
        "SEED": 42,
        "learning_rate": 1e-4,
        "lambda_cls": 10.0,
        "lambda_reg_pt": 1e-2,
        "lambda_charge": 1.0,
        "pooling_type": "attention",
        "dropout": 0.1,
        "d_ff": 512,
    }

    if config_path is not None:
        with open(config_path) as f:
            saved_config = json.load(f)
        # Accept the original training config.json as well; do not inherit
        # its machine-specific paths or the old inference epoch selection.
        config.update({key: saved_config[key] for key in config if key in saved_config})

    return config


def get_weights_file_path(base_folder, model_folder, epoch):
    """Return the original checkpoint filename convention."""
    return str(Path(base_folder) / model_folder / "weights" / f"tmodel_{epoch}.pt")
