# MediVision AI 2.0

A modular Streamlit research demonstration for medical image experiments and multilingual education. The existing Gemini educational chatbot remains available. This is not a medical device.

## Current capabilities

- Home, Medical Image Lab, AI Chatbot, Model Performance, Research Report and About pages
- Local PNG/JPEG preview and explicit specialty confirmation
- Separate YOLO detection and classification adapters for orthopedics, pulmonology and ophthalmology
- Optional routing with a separately trained, evaluated and explicitly validated local classifier
- English, Hindi and Telugu chat, session history, optional local speech features and grounded output explanations
- Registry-backed metrics and downloadable JSON reports
- Local training and evaluation scripts for detection and classification

**No datasets, trained medical weights, validated router or evaluation metrics are bundled.** The lab displays “Model not configured” until you provide matching local artifacts. The application has not been clinically validated. Experimental outputs cannot confirm or exclude disease. Never use this demo for patient care.

## Windows setup

Install Python 3.11 or 3.12 and enable **Add Python to PATH**. Open PowerShell in the project folder.

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

Use `-3.11` if that is your installed version. PyTorch and Ultralytics can require a substantial download. CPU inference is the default.

Get a key from [Google AI Studio](https://aistudio.google.com/apikey). In the same PowerShell window, enter this command and paste the key into the hidden prompt.

~~~powershell
$env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new("", (Read-Host "Gemini API key" -AsSecureString)).Password
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

Open http://localhost:8501 if the browser does not open automatically. Press **Ctrl+C** to stop the app. The variable is available to this shell and its child processes. Remove it afterward with `Remove-Item Env:GEMINI_API_KEY`. The default Gemini model is `gemini-3.5-flash-lite`. Set `GEMINI_MODEL` to another supported model ID if needed.

Chat text and recent chat history are sent to Google. Image bytes, filenames and bounding boxes are never sent. Explanations use a constrained Gemini response to select a local explanation template. Recorded labels and scores are rendered locally. Optional reviewed label descriptions can be supplied in the registry. Avoid entering patient information in chat.

## Configure local models

For Streamlit Community Cloud, see [Cloud checkpoints](docs/streamlit_cloud_models.md).
Missing pretrained files can be loaded on demand from the pinned public sources.

Local research adapters also support the configured bone Faster R-CNN and
retinal MobileNetV3 models. See [Bone and retinal model setup](docs/bone_retina_models.md)
for checkpoint sources, licenses, limitations and usage.

The chest research detector also supports a locally stored RF-DETR-S ONNX
checkpoint. See [Chest detector setup and limitations](docs/chest_detector.md)
for its source, checksum, license and demo instructions. It remains unvalidated.

1. Train on appropriately licensed, de-identified research data using the scripts below, or obtain a trusted, separately trained checkpoint and its provenance.
2. Edit `model_registry.json`. Set the model's `weights` to the local best.pt path, `training_file` to the generated training_manifest.json, `classes` to the exact ordered class names, and `dataset` to the dataset name. Set `training_status` to `trained` only after successful training.
3. Run evaluation and set `evaluation_file` to its JSON output. Set `validation_status` to `validated` only after a documented independent review. Evaluation alone does not establish clinical validation.
4. Optionally add `class_descriptions` keyed by language code and then class name. Use reviewed educational descriptions. Missing descriptions fall back to general explanations of model outputs.

The registry checks the checkpoint hash against its training manifest and evaluation artifact. Use only trusted local checkpoints. The app verifies task and class ordering before inference. A generic pretrained detector is never enabled as a medical model. No automatic weight downloads occur in the lab.

For optional routing, copy `templates/router.example.json` into the registry's `router` field. Supply a trained classification checkpoint, its manifest and matching evaluation, reviewed `validation_status`, and a `specialty_map` from each class name to `orthopedics`, `pulmonology` or `ophthalmology`. Only enable it after reviewing performance on an independent, representative set. Routing remains manual until these conditions are met. Users can override a router selection.

## Dataset preparation

Use only data you have permission to use. Keep datasets and checkpoints outside the repository. Remove identifying information from pixels and filenames. Consult your institution's research and data-handling requirements.

For detection, edit `templates/detection_dataset.yaml` with an absolute dataset root and the actual class names in annotation-ID order. The expected layout includes `images/train`, `images/val`, `images/test` and corresponding `labels` directories. Each YOLO label row contains a class ID and normalized box center, width and height.

For single-label classification, use a folder per class in each split.

~~~text
retina_dataset/
  train/<class_name>/*.png
  val/<class_name>/*.png
  test/<class_name>/*.png
~~~

Class folder names must match across splits. Use `templates/patient_splits.csv` as a manifest with `patient_id,image_path,split` columns. Paths are relative to the manifest or absolute. Include every image and use pseudonymous patient IDs. All images from one patient must stay in one split. The scripts check coverage and overlap. If identifiers truly are unavailable, use `--no-patient-ids` and document the leakage risk. Split data before training and reserve the test set for final evaluation.

## Train and evaluate

Provide an existing local pretrained YOLO checkpoint of the correct task. Generic pretrained weights may be used as initialization for fine-tuning. They cannot be registered for medical inference without a successful training manifest. Replace the example paths with your own.

~~~powershell
$python = ".\.venv\Scripts\python.exe"
& $python scripts/train_detector.py --weights C:/research/pretrained-detector.pt --data C:/research/bone.yaml --dataset-name bone-research --patient-manifest C:/research/patients.csv --epochs 20 --device cpu --name bone
& $python scripts/evaluate_detector.py --weights research_runs/bone/weights/best.pt --data C:/research/bone.yaml --dataset-name bone-research --patient-manifest C:/research/patients.csv --split test --output C:/research/bone-evaluation.json
~~~

The actual run directory may have a numbered suffix. Use the path printed by the training script, typically `research_runs/bone/weights/best.pt` for the command above.

~~~powershell
& $python scripts/train_classifier.py --weights C:/research/pretrained-classifier.pt --data C:/research/retina_dataset --dataset-name retina-research --patient-manifest C:/research/retina-patients.csv --epochs 20 --device cpu --name retina
& $python scripts/evaluate_classifier.py --weights research_runs/retina/weights/best.pt --data C:/research/retina_dataset --dataset-name retina-research --patient-manifest C:/research/retina-patients.csv --split test --output C:/research/retina-evaluation.json
~~~

Training writes a manifest only after a best checkpoint exists. Evaluation writes metrics only after validation completes. Detection reports precision, recall and mAP. Classification reports top-1/top-5 and, when a confusion matrix is available, macro precision and recall with zero for undefined class ratios. Results depend on the data and evaluation protocol. Use a separate held-out test set and document limitations.

## Optional audio

Read-aloud uses a browser's local speech voice when available. If no local voice exists, it displays a message. For optional local speech-to-text, install `requirements-audio.txt` and set `MEDIVISION_WHISPER_MODEL` to an existing local faster-whisper CTranslate2 model directory. No model is downloaded by the app. Audio is processed locally and the user chooses whether to submit the transcription to chat.

~~~powershell
& $python -m pip install -r requirements-audio.txt
$env:MEDIVISION_WHISPER_MODEL = "C:/research/local-whisper-model"
~~~

## Tests and documentation

See [Orthopedics reference comparison](docs/box_comparison.md) for the optional
annotation format and interpretation of IoU.

See [Evaluation guide](docs/evaluation_guide.md) for the expected result format,
current evaluator limitations and independent evaluation protocols.

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
~~~

Tests use synthetic fixtures and mocked API calls. See [Architecture](docs/architecture.md) and [Demo guide](docs/demo.md). Real training and inference require compatible local weights, datasets and installed ML dependencies.

## References

- [Ultralytics detection](https://docs.ultralytics.com/tasks/detect/)
- [Ultralytics classification](https://docs.ultralytics.com/tasks/classify/)
- [Ultralytics training](https://docs.ultralytics.com/modes/train/)
- [Ultralytics validation](https://docs.ultralytics.com/modes/val/)
- [Google Gen AI SDK](https://ai.google.dev/gemini-api/docs/libraries)
