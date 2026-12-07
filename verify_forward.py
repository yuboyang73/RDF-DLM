"""Build the packaged model and check one random-input CPU forward pass."""

import os
from tempfile import TemporaryDirectory


def main():
    with TemporaryDirectory(prefix="yolo12n-rdf-dlm-") as scratch:
        os.environ.update(
            YOLO_CONFIG_DIR=scratch,
            MPLCONFIGDIR=scratch,
            YOLO_OFFLINE="true",
            YOLO_AUTOINSTALL="false",
        )
        from model import build_model

        import torch

        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.manual_seed(0)
        model = build_model().eval()
        parameters = sum(parameter.numel() for parameter in model.parameters())
        if parameters != 2_710_349 or model.stride.tolist() != [8, 16, 32, 4]:
            raise RuntimeError(f"Unexpected model structure ({parameters} parameters, strides {model.stride.tolist()})")

        image = torch.rand(1, 3, 640, 640, device="cpu")
        with torch.inference_mode():
            predictions = model(image)[0]
        if predictions.shape != (1, 5, 34_000) or not torch.isfinite(predictions).all():
            raise RuntimeError(f"Invalid prediction tensor with shape {tuple(predictions.shape)}")

        print(f"PASS | CPU | input {tuple(image.shape)} | output {tuple(predictions.shape)} | {parameters:,} parameters")


if __name__ == "__main__":
    main()
