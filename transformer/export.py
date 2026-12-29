import argparse
from pathlib import Path

import torch

from config import get_config
from model_TPMT import build_transformer


parser = argparse.ArgumentParser(description="Export Soft Tau Transformer weights")
parser.add_argument("--weights", required=True, help="Training checkpoint (.pt)")
parser.add_argument("--config", help="Training configuration JSON")
parser.add_argument("--output", required=True, help="Output state_dict file (.pth)")
args = parser.parse_args()

config = get_config(args.config)

model = build_transformer(
    input_features=config["feature_size"],
    num_classes=config["num_classes"],
    embed_dim=config["embed_dim"],
    pooling_type=config["pooling_type"],
    N_enc=config["num_layers"],
    h=config["num_heads"],
    dropout=config["dropout"],
    d_ff=config["d_ff"],
)

checkpoint = torch.load(args.weights, map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"], strict=True)
model.eval()

export_path = Path(args.output).expanduser()
export_path.parent.mkdir(parents=True, exist_ok=True)

torch.save(model.state_dict(), export_path)

print(f"Model weights exported to: {export_path}")