# Architecture

## Application flow

1. `app.py` sets the theme, language and navigation.
2. `medvision/dashboard.py` renders the six pages. Streamlit session state holds the current upload, conversation and latest research output.
3. `medvision/registry.py` reads `model_registry.json`. A checkpoint requires a matching training manifest and exact class list before it can be used.
4. `medvision/adapters.py` loads the configured local checkpoint on CPU. Detection returns boxes, labels and scores. Classification returns the highest-scoring image-level class.
5. `medvision/routing.py` allows a local router only when its training manifest, matching evaluation and explicit validation status are present. Otherwise the user must select and confirm a specialty.
6. `education.py` sends text to Gemini. Image bytes never enter this module. The output explanation feature asks Gemini to choose one of three explanation focuses and renders the actual recorded labels and scores locally. Reviewed descriptions can be added to the registry.
7. `medvision/training.py` implements the shared training and evaluation workflow. The four scripts in `scripts/` expose task-specific commands.

## Data and boundaries

The app keeps uploaded images in memory for the active session and does not intentionally save them to disk. The user can remove the image and results in the lab. Streamlit and the deployment environment may have their own operational retention settings. A report export contains model metadata and the latest output without image bytes or filenames.

Gemini receives chat text and recent text history. For a research-output explanation it receives only the task and a constrained request for an explanation focus. Model labels, scores, images and bounding boxes remain local in that workflow. Speech recognition, when configured, uses a local Whisper model. Read-aloud requires a local browser voice.

The registry is a human-maintained research record. A training manifest and hash establish artifact consistency, not clinical validity. Validation status requires independent review. Scores are model outputs, not clinical probabilities.

## Artifact format

The training script writes `training_manifest.json` beside `best.pt` after successful training. It records the task, ordered classes, dataset name, status and checkpoint SHA-256. The evaluation script writes a JSON file with task, classes, dataset, split, checkpoint SHA-256 and numeric metrics. The dashboard rejects evaluation artifacts that do not match the current checkpoint and class mapping.

The optional router uses the same artifact format with a classification task. Its `specialty_map` maps each class to a supported specialty. A matching evaluation and `validation_status: validated` are required before the routing button appears.

## Limitations

There are no bundled medical models or datasets. No result establishes or excludes a disease. Review dataset rights, labeling quality, population coverage, patient separation and independent test results before interpreting any research output. The classification adapter supports one class per image. Detection thresholds use the Ultralytics default. Model loading and inference may be slow on CPU.
