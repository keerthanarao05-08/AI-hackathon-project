# RF-DETR-S chest research detector

The chest detector runs locally on CPU using ONNX Runtime. It is an experimental
research demonstration and cannot confirm or exclude disease. It must not be
used for diagnosis, screening, triage or treatment decisions.

## Source and provenance

- Model card and license — [Hugging Face](https://huggingface.co/kcheung-inno/nih-chestxray14-rfdetr-small)
- Pinned revision — `4b48583400f3a150db67f8525ac50776f7811b74`
- Checkpoint — `local_models/chest/rfdetr_nih.onnx`
- SHA-256 — `426d2874858d5476c215893392c827977fa301e8b4e1e1a2f85ae01b74aa19c6`
- License — Apache-2.0, as declared by the publisher. See the
  [license](https://huggingface.co/kcheung-inno/nih-chestxray14-rfdetr-small/blob/4b48583400f3a150db67f8525ac50776f7811b74/LICENSE)
  and [licensing notes](https://huggingface.co/kcheung-inno/nih-chestxray14-rfdetr-small/blob/4b48583400f3a150db67f8525ac50776f7811b74/LICENSING.md).
- Training — the publisher reports fine-tuning RF-DETR-S on the NIH ChestX-ray14
  box-annotated subset. No training was performed in this project.

The checkpoint is excluded from Git by the existing `local_models/` rule.
If moving to another machine, obtain it from the pinned revision and verify the
hash above. Keep applicable license and notice files when redistributing.
Dataset terms are separate from the checkpoint license. The NIH Clinical Center
provided the data. See the [data terms](https://huggingface.co/kcheung-inno/nih-chestxray14-rfdetr-small/blob/4b48583400f3a150db67f8525ac50776f7811b74/DATA_LICENSE.md),
[NIH download site](https://nihcc.app.box.com/v/ChestXray-NIHCC), and Wang et al.,
*ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised
Classification and Localization of Common Thorax Diseases*, CVPR 2017,
[DOI](https://doi.org/10.1109/CVPR.2017.369).

## Running

Install dependencies with `python -m pip install -r requirements.txt` in your
project environment, then start Streamlit with `python -m streamlit run app.py`.
Open Medical Image Lab, upload a permitted de-identified PNG/JPEG, select and
confirm Pulmonology, and choose Run experimental analysis.

The adapter follows the upstream RGB bilinear resize to 576 × 576, ImageNet
normalization and NCHW float32 input. It applies sigmoid to the first eight
logits, selects the best class per query, and converts normalized center/size
boxes to original-image pixel coordinates. It uses the upstream demo's 0.25
threshold without NMS. Scores are not clinical probabilities.

The publisher reports low detection performance and no clinical validation.
The project has not independently evaluated the model. The registry therefore
keeps `validation_status` set to `unvalidated` and `evaluation_file` empty.
The other specialties continue using their existing YOLO adapters.
