# LungCancer_XRay

## Single-Model Branch

This branch contains the single-model pipeline for chest X-ray classification:
- `app.py` Streamlit interface
- `src/Single_data_preprocessing.py`
- `src/Singel_divide_data.py`
- `src/Single_transfer_data.py`
- `src/Single_Models.py`
- `src/Single_train_step.py`
- `data/NIH_data` and `data/Pneu_data`
- `Model/` outputs and saved weights

## Setup

Recommended order:

1. Install CPU-only PyTorch and torchvision:

```bash
pip install torch==2.2.1 torchvision==0.17.1 --index-url https://download.pytorch.org/whl/cpu
```

2. Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

> Do not install a CUDA-specific PyTorch wheel. The above command installs the CPU-only PyTorch build.

## Run the app

From the repository root:

```bash
streamlit run app.py
```

## Notes

- The project uses the single-model pipeline only.
- The `requirements.txt` file contains the Python packages needed for the app and single-model code.
- `app.py` is updated to work with the last project changes and uses the single-model data pipeline.
