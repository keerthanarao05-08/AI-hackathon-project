# Evaluating the research models

The Model Performance page reads a local JSON file referenced by each model's
`evaluation_file`. All three entries currently have this set to null. No local
evaluation results are bundled. The published chest and bone model cards report
their authors' experiments. These are not results reproduced by MediVision.
The retinal card does not provide an independently verified evaluation here.

## Expected JSON

The registry accepts a record with `task`, ordered `classes`,
`weights_sha256`, `split` (val or test) and a nonempty `metrics` object
containing finite numeric values. The checkpoint hash, task and class order must
match the registry. The evaluation scripts also record `dataset`, `origin`
and `generated_by`. Use `origin: local` only for a genuinely executed local
evaluation. Records without a source are shown as unverified. Author-reported
records must be identified as `author_reported` and carry their source.

Do not create placeholder metrics. Store actual results outside Git, then set
`evaluation_file` to the resulting path. A matching record does not establish
clinical validity. Keep `validation_status` as `unvalidated` until an
appropriate independent review has been completed.

## Important tooling limitation

`scripts/evaluate_detector.py` and `scripts/evaluate_classifier.py` use
Ultralytics YOLO. They do not evaluate the configured Faster R-CNN, RF-DETR
ONNX or MobileNetV3 checkpoints. Do not point those scripts at these files.
The following protocols describe the work required for a separate evaluator.
No such independent evaluation has been run yet.

## Prepare an independent test set

1. Obtain permission for the data and check its terms. Preserve original
   annotations and use de-identified data in approved local storage.
2. Verify the test patients and images do not overlap training, tuning or
   threshold-selection data. Record dataset version, split, class mapping,
   preprocessing and patient grouping. If overlap cannot be ruled out, disclose it.
3. Fix the protocol and thresholds before examining test results. Report sample
   counts, exclusions and class support. Use patient-level uncertainty estimates
   where identifiers permit.

## Orthopedics

Use fracture bounding boxes and fracture-free images with reviewed annotations.
[GRAZPEDWRI-DX](https://www.nature.com/articles/s41597-022-01328-z) is a
possible external pediatric wrist dataset. Its population differs from FracAtlas;
check patient overlap and scope before calling it independent. Convert boxes
to original-image pixel coordinates after checking image orientation and any
16-bit conversion. Compare the detector's predicted boxes to reference boxes
using IoU and one-to-one matching. Report fracture AP at specified IoU
thresholds, recall and false positives per image. The app uses the detector
alone and filters at 0.25; state the score floor and maximum detections used for
evaluation. The app's filtered boxes may be insufficient for full AP curves.

## Pulmonology

[VinDr-CXR](https://physionet.org/content/vindr-cxr/1.0.0/) provides
radiologist boxes and requires credentialed access. Check overlap with the
NIH training data and map only findings with equivalent definitions. Do not
count unannotated classes as negatives. Document DICOM conversion, reader
aggregation and image resizing. Use the RF-DETR preprocessing and decoding in
`medvision/onnx_detector.py`, then compare original-coordinate boxes with
reference boxes using IoU matching. Report per-class AP and mAP with the IoU
range, class support and score filtering. Restrict the report to mapped classes.

## Ophthalmology

[IDRiD](https://idrid.grand-challenge.org/Data/) provides fundus images and
DR grading labels. The retinal model card does not identify its exact training
dataset version, so establish non-overlap before describing IDRiD or any other
set as independent. Match the five grade definitions and use the documented
224 × 224 RGB preprocessing. Compare the predicted grade with the reference
grade. Report the confusion matrix, per-class precision/recall/F1, macro
averages and quadratic weighted kappa for ordinal grades. Include class counts
and document ungradable images.

These are research evaluations. Clinical validation requires additional
independent expert review and an appropriate study design.
