# Bone and retinal research models

Both models run locally on CPU. Results are experimental and cannot establish or
exclude disease. Neither model has been independently evaluated or clinically
validated in MediVision. The registry has no evaluation files or metrics for them.

## Orthopedics

- [FracAtlas fracture model repository](https://huggingface.co/akinchanJain7/fracture-detection-model)
- Checkpoint `detector_s42_best.pt`, revision
  `9878b164167068a8a426e705013844d85e542fd1`
- SHA-256 `4a87100d08b1c998c5599016755271dfbda661d8b38bbee3494aef2863ab24c3`
- The publisher declares MIT. The [reference project](https://github.com/Akinchan-Jain-7/fracatlas-fracture-detection)
  includes the MIT license and identifies the training data as FracAtlas
  ([CC BY 4.0](https://doi.org/10.6084/m9.figshare.22363012)).
- Faster R-CNN v2 with ResNet-50 and FPN returns fracture boxes. The adapter
  converts the image to grayscale and repeats it across three channels. It
  displays scores at or above 0.25 as a UI threshold. This threshold is not
  clinically calibrated.
- The reference demo gates boxes with a separate classifier. MediVision uses
  the detector alone. Its performance may differ from the combined demo.
  Hardware and growth plates can cause errors, and the source covers a limited
  range of musculoskeletal views.

## Ophthalmology

- [MobileNetV3-Large DR model repository](https://huggingface.co/Aniket-1234/mobilenetv3-diabetic-retinopathy)
- Checkpoint `pytorch_model.bin`, revision
  `df1aaf9e8af3457ab0eb7ad9320e8f6bff13c8ac`
- SHA-256 `c369295d895f0df8c1fc8b69a2b89a271d1fb147bf3489233863bc1cdba21bd9`
- The publisher declares MIT and reports training on Kaggle Diabetic
  Retinopathy Detection. The model card does not specify the exact dataset
  version. Check the dataset's separate terms before using or sharing data.
- Input is a color fundus image resized to 224 × 224 with ImageNet
  normalization. The classifier returns one of No DR, Mild, Moderate, Severe
  or Proliferative DR. It cannot localize lesions.

The checkpoint licenses are publisher declarations. Training histories are
author-reported. Keep applicable upstream license and attribution notices when
redistributing material.

## Run

Checkpoints are stored under `local_models/`, which is excluded from Git.
If moving the project, download the pinned files above and verify their hashes
before use. Install dependencies in the existing environment and start Streamlit
from PowerShell.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

In Medical Image Lab, upload a permitted de-identified PNG/JPEG, select and
confirm the matching specialty, and choose **Run experimental analysis**.
The chest model and Gemini integration remain separate. No images are sent
to Gemini by these adapters.
