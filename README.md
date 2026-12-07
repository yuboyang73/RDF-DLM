# YOLO12n-RDF-DLM

This package builds the paper’s single-class deer detector. Residual Detail Fusion (RDF) adds a stride-4 detection branch, and Dynamic Local Mixing (DLM) refines the P3 detection input. The model retains the 80-channel classification branches used in the experiments.

## Run a forward check

Run these commands from the extracted directory in a Python 3.13 virtual environment.

```sh
python -m pip install -r requirements.txt
python verify_forward.py
```

The script initializes the model with random weights and runs one CPU forward pass on a random FP32 tensor of shape `(1, 3, 640, 640)`. It checks for a finite prediction tensor of shape `(1, 5, 34000)`, giving box coordinates and a deer score at each prediction location. The ZIP contains source and model configuration only, with dependencies installed separately.

## Sources and license

The detector uses Ultralytics YOLO12n and its existing AGPL-3.0 license. [LICENSE](LICENSE)

DLM implements the large-small convolution described by Wang et al. in PyTorch. [LSNet: See Large, Focus Small (CVPR 2025)](https://openaccess.thecvf.com/content/CVPR2025/html/Wang_LSNet_See_Large_Focus_Small_CVPR_2025_paper.html)
