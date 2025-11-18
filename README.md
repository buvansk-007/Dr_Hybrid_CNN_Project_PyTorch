# DR_Hybrid_CNN_Project_PyTorch

Two-stage Diabetic Retinopathy detection and severity grading implemented in PyTorch.

## Structure

- `data/raw/` - original images (organized by class folders)
- `data/processed/` - outputs of preprocessing
- `STAGE1_SPLIT/` - train/val/test for stage 1 (binary)
- `STAGE2_SPLIT/` - train/val/test for stage 2 (severity)
- `scripts/` - all scripts (preprocess, train, evaluate, predict, gradcam)
- `models/` - saved weights
- `results/` - plots, metrics
- `config/` - config yaml files for stage1 and stage2

## Quick start

1. Create virtual environment and install dependencies:

```bash
python -m venv venv
venv\Scripts\activate     # Windows
pip install -r requirements.txt