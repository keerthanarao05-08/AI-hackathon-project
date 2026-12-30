# Streamlit Cloud checkpoints

The app uses local files when present. Otherwise, after confirming a specialty
in Medical Image Lab, select **Load research checkpoint**. The app retrieves the
pinned public file from Hugging Face, checks its SHA-256 against the registry,
and reuses the Hub cache on subsequent interactions. No model is downloaded
merely by visiting Home or Model Performance.

The cloud filesystem and cache can be cleared when an instance restarts.
Load the checkpoint again if needed. Downloads require outbound access and
enough disk and memory for the selected model. A failed download leaves the
model unavailable and can be retried.

## Sources

The registry records the model-card licenses, pinned revisions and expected
checksums. Dataset terms are separate from checkpoint licenses.

| Model | Pinned download | Publisher-declared license |
|---|---|---|
| Bone | [detector_s42_best.pt](https://huggingface.co/akinchanJain7/fracture-detection-model/resolve/9878b164167068a8a426e705013844d85e542fd1/detector_s42_best.pt) | MIT |
| Chest | [rfdetr_nih.onnx](https://huggingface.co/kcheung-inno/nih-chestxray14-rfdetr-small/resolve/4b48583400f3a150db67f8525ac50776f7811b74/rfdetr_nih.onnx) | Apache-2.0 |
| Retina | [pytorch_model.bin](https://huggingface.co/Aniket-1234/mobilenetv3-diabetic-retinopathy/resolve/df1aaf9e8af3457ab0eb7ad9320e8f6bff13c8ac/pytorch_model.bin) | MIT |

See `model_registry.json` for the SHA-256 values and source model cards.
Keep applicable license and attribution notices when redistributing material.
No patient images are downloaded by this mechanism.

## Deploy

Commit the application code, registry and requirements to the deployed
repository. Keep `local_models/` excluded from Git. In Streamlit Community
Cloud, deploy or reboot the app using the updated branch. Preserve the
existing Gemini configuration in Cloud Secrets or environment settings.
The model downloads do not require a Gemini key.

The outputs remain experimental research outputs. Loading a checkpoint does
not change its validation status.
