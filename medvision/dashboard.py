"""Streamlit pages for the research dashboard."""
import hashlib
import io
import json

import streamlit as st
from PIL import Image, UnidentifiedImageError

from education import ChatUnavailable, MissingAPIKey, answer_question, explain_findings, has_api_key
from .adapters import ModelUnavailable, analyze, draw_detections
from .audio import speech_html, transcribe_local
from .box_comparison import MAX_ANNOTATION_BYTES, compare_boxes, draw_reference, parse_reference
from .model_downloads import CheckpointUnavailable, can_download, download_checkpoint
from .registry import SPECIALTIES, evaluation, evaluation_record, file_digest, weights_path
from .routing import routing_available, suggest_specialty


def _read_image(raw):
    with Image.open(io.BytesIO(raw)) as image:
        if image.format not in {"PNG", "JPEG"} or image.width * image.height > 25_000_000:
            raise ValueError("Unsupported image")
        image.load()
        return image.convert("RGB")


def _image_lab(registry):
    st.header("Medical Image Lab")
    st.caption("Local research inference · PNG or JPEG · maximum 10 MB / 25 megapixels")
    st.info("Choose the correct specialty yourself unless a validated local router is configured. "
            "Outputs are experimental and cannot confirm or exclude disease.")
    upload = st.file_uploader("Upload a research image", type=["png", "jpg", "jpeg"],
                              key=f"lab_upload_{st.session_state.get('upload_version', 0)}")
    if upload is not None:
        raw = upload.getvalue()
        if len(raw) > 10 * 1024 * 1024:
            st.warning("The image exceeds 10 MB.")
            return
        digest = hashlib.sha256(raw).hexdigest()
        if digest != st.session_state.get("image_digest"):
            try:
                _read_image(raw)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
                st.warning("Please choose a valid PNG or JPEG.")
                return
            st.session_state["image_bytes"] = raw
            st.session_state["image_digest"] = digest
            st.session_state.pop("confirmed_specialty", None)
            st.session_state.pop("lab_result", None)
    raw = st.session_state.get("image_bytes")
    if not raw:
        st.caption("Upload an image to begin. No sample predictions are shown.")
        return
    image = _read_image(raw)
    st.image(image, caption="Original research image", use_container_width=True)
    if st.button("Remove image and results"):
        for key in ("image_bytes", "image_digest", "confirmed_specialty", "lab_result"):
            st.session_state.pop(key, None)
        st.session_state["upload_version"] = st.session_state.get("upload_version", 0) + 1
        st.rerun()

    router = registry.get("router")
    if routing_available(router):
        if st.button("Route with validated model"):
            try:
                specialty, score = suggest_specialty(router, image)
                st.session_state["confirmed_specialty"] = specialty
                st.session_state.pop("lab_result", None)
                st.info(f"Router selected {SPECIALTIES[specialty]} ({score:.2f}). You can override it below.")
            except (ModelUnavailable, ValueError, KeyError):
                st.warning("Router unavailable. Select the specialty manually.")
    else:
        st.caption("Automatic routing unavailable · manual confirmation required.")

    with st.form("specialty_confirmation"):
        specialty = st.selectbox("Specialty", list(SPECIALTIES), index=None,
                                 format_func=SPECIALTIES.get, key="lab_specialty")
        confirm = st.checkbox("I confirm this image belongs to the selected specialty.")
        submitted = st.form_submit_button("Confirm specialty")
    if submitted:
        if specialty and confirm:
            st.session_state["confirmed_specialty"] = specialty
            st.session_state.pop("lab_result", None)
        else:
            st.warning("Select and confirm a specialty first.")
    specialty = st.session_state.get("confirmed_specialty")
    if not specialty:
        return
    st.caption("Confirmed specialty · " + SPECIALTIES[specialty])
    models = [m for m in registry["models"] if m["specialty"] == specialty]
    if not models:
        st.info("Model not configured")
        return
    model = st.selectbox("Research model", models, format_func=lambda m: m["name"],
                         key="lab_model_" + specialty)
    path = weights_path(model)
    if not path:
        if can_download(model):
            st.info("The research checkpoint is not cached on this server yet.")
            if st.button("Load research checkpoint", key="load_checkpoint_" + model["id"]):
                try:
                    with st.spinner("Loading the research checkpoint…"):
                        download_checkpoint(model)
                    st.rerun()
                except CheckpointUnavailable as error:
                    st.warning(str(error))
        else:
            st.info("Model not configured")
        return
    fingerprint = file_digest(path)
    if st.button("Run experimental analysis"):
        st.session_state.pop("lab_result", None)
        try:
            with st.spinner("Running local CPU inference"):
                result = analyze(model, image)
            st.session_state["lab_result"] = {
                **result, "model_id": model["id"], "model_name": model["name"],
                "weights_sha256": fingerprint, "image_digest": st.session_state["image_digest"],
            }
        except (ModelUnavailable, ValueError, IndexError, TypeError):
            st.warning("The local model could not run. Check its task and class mapping.")
    result = st.session_state.get("lab_result")
    if (not result or result["model_id"] != model["id"] or result["weights_sha256"] != fingerprint
            or result["image_digest"] != st.session_state["image_digest"]):
        return
    st.subheader("Experimental output")
    st.warning("Research output only. Scores do not establish a diagnosis or rule out disease.")
    bone = model.get("format") == "torchvision_fracture"
    if result["task"] == "detect":
        st.image(draw_detections(image, result["findings"], numbered_predictions=bone),
                 caption="Predicted research regions · not confirmed fractures" if bone else "Predicted boxes",
                 use_container_width=True)
    if bone:
        if "score_threshold" in result:
            st.caption(f'Display threshold: score ≥ {result["score_threshold"]:.2f} · '
                       f'Detector internal score floor: {result["internal_score_floor"]:.2f}')
        else:
            st.caption("Threshold was not recorded for this result. Run analysis again.")
        st.caption("Scores are model confidence scores and do not establish a clinical probability.")
    if result["findings"]:
        if bone:
            st.dataframe([{"Prediction": i, "Predicted label": f["label"], "Model score": f["score"]}
                          for i, f in enumerate(result["findings"], 1)], hide_index=True)
        else:
            st.dataframe([{"Research label": f["label"], "Model score": f["score"]}
                          for f in result["findings"]], hide_index=True)
    else:
        st.info("No boxes were returned at the model's default threshold.")
    if bone:
        _reference_comparison(image, result["findings"], st.session_state["image_digest"])
    st.caption("Open AI Chatbot to request a grounded educational explanation.")


def _reference_comparison(image, findings, image_digest):
    with st.expander("Optional reference annotation comparison"):
        st.caption("Upload a separately prepared annotation for this exact image. "
                   "Reference labels are supplied by you and are not verified by the app.")
        st.code(f"Image SHA-256: {image_digest}\nWidth: {image.width}\nHeight: {image.height}",
                language=None)
        annotation = st.file_uploader("Reference annotation JSON", type=["json"],
                                      key="bone_reference_" + image_digest)
        if annotation is None:
            st.caption("No reference supplied. See docs/box_comparison.md for the format.")
            return
        if annotation.size > MAX_ANNOTATION_BYTES:
            st.warning("Annotation file exceeds 1 MB.")
            return
        try:
            references = parse_reference(annotation.getvalue(), image_digest, image.size)
            rows = compare_boxes(findings, references, image.size)
        except (ValueError, KeyError, TypeError) as error:
            st.warning("Annotation could not be compared: " + str(error))
            return
        st.image(draw_reference(image, references), caption="Supplied reference boxes · unverified",
                 use_container_width=True)
        if rows:
            st.dataframe(rows, hide_index=True)
        else:
            st.info("No predicted boxes are available for comparison.")
        st.caption("IoU is the intersection area divided by the union area. Overlap means IoU > 0. "
                   "Each prediction is compared independently with its best same-label reference. "
                   "This single-image comparison does not establish clinical accuracy.")


FOCUS_TEXT = {
    "en": {
        "label": "The labels below are the model's research classes. They are not confirmed conditions.",
        "score": "A model score describes the model's relative confidence. It is not a clinical probability.",
        "task": "Detection returns boxes around predicted regions. Classification assigns a class to the whole image.",
    },
    "hi": {
        "label": "नीचे दिए गए लेबल मॉडल की शोध श्रेणियाँ हैं। ये पुष्टि किए गए रोग नहीं हैं।",
        "score": "मॉडल स्कोर उसकी सापेक्ष विश्वसनीयता बताता है। यह नैदानिक संभावना नहीं है।",
        "task": "डिटेक्शन अनुमानित क्षेत्रों के बॉक्स देता है। वर्गीकरण पूरी छवि को एक श्रेणी देता है।",
    },
    "te": {
        "label": "క్రింది లేబుళ్లు మోడల్ పరిశోధన వర్గాలు. ఇవి నిర్ధారించిన వ్యాధులు కావు.",
        "score": "మోడల్ స్కోరు దాని సాపేక్ష నమ్మకాన్ని సూచిస్తుంది. ఇది వైద్యపరమైన సంభావ్యత కాదు.",
        "task": "డిటెక్షన్ అంచనా ప్రాంతాలకు బాక్సులు ఇస్తుంది. వర్గీకరణ మొత్తం చిత్రానికి ఒక వర్గాన్ని ఇస్తుంది.",
    },
}


def _chat(lang, t, registry):
    st.header("AI Chatbot")
    st.write(t["chat_help"])
    if not has_api_key():
        st.info(t["missing_key"])
    history = st.session_state.setdefault("history_" + lang, [])
    for role, message in history:
        with st.chat_message(role):
            st.write(message)
            if role == "assistant":
                with st.expander("Read aloud"):
                    import streamlit.components.v1 as components
                    components.html(speech_html(message, lang), height=45)
    with st.expander("Optional speech-to-text"):
        st.caption("Records audio locally. Requires faster-whisper and a local model.")
        recording = st.audio_input("Record a question", key="record_" + lang)
        if recording and st.button("Transcribe locally", key="transcribe_" + lang):
            try:
                text = transcribe_local(recording.getvalue(), lang)
                if text:
                    st.session_state["transcript_" + lang] = text
                else:
                    st.warning("No speech was recognized.")
            except Exception:
                st.warning("Local speech recognition is unavailable. Check the optional setup.")
        transcript = st.session_state.get("transcript_" + lang, "")
        if transcript:
            st.write(transcript)
            if st.button("Ask transcribed question", key="ask_audio_" + lang):
                st.session_state["pending_" + lang] = transcript
                st.session_state.pop("transcript_" + lang, None)
                st.rerun()
    result = st.session_state.get("lab_result")
    if result and result.get("findings"):
        with st.expander("Explain latest research output"):
            st.caption("Gemini selects an explanation focus. Recorded labels and scores are rendered locally. No image is sent.")
            st.dataframe(result["findings"], hide_index=True)
            if st.button("Request educational explanation"):
                try:
                    focus = explain_findings(result, lang)
                    labels = "\n".join(f'- {f["label"]} · {f["score"]:.3f}' for f in result["findings"])
                    explanation = FOCUS_TEXT[lang][focus] + "\n\n" + labels
                    model = next((m for m in registry["models"] if m["id"] == result["model_id"]), {})
                    descriptions = model.get("class_descriptions", {}).get(lang, {})
                    for label in dict.fromkeys(f["label"] for f in result["findings"]):
                        if label in descriptions:
                            explanation += f"\n\n**{label}** · {descriptions[label]}"
                    history.extend([("user", t["chat"] + " · research output"),
                                    ("assistant", explanation)])
                    st.rerun()
                except MissingAPIKey:
                    st.warning(t["missing_key"])
                except ChatUnavailable:
                    st.warning(t["chat_error"])
    with st.expander(t["examples"]):
        for index, topic in enumerate(t["topics"]):
            if st.button(topic, key=f"topic_{lang}_{index}"):
                st.session_state["pending_" + lang] = topic
                st.rerun()
    question = st.chat_input(t["ask"], key="chat_" + lang)
    question = question or st.session_state.pop("pending_" + lang, None)
    if question:
        try:
            with st.spinner(t["bot"]):
                answer = answer_question(question, lang, history)
            history.extend([("user", question), ("assistant", answer)])
            st.rerun()
        except MissingAPIKey:
            st.warning(t["missing_key"])
        except ChatUnavailable:
            st.warning(t["chat_error"])
    if st.button(t["clear"], key="clear_" + lang):
        st.session_state["history_" + lang] = []
        st.rerun()


def _performance(registry):
    import pandas as pd
    st.header("Model Performance")
    for model in registry["models"]:
        with st.container(border=True):
            st.subheader(model["name"])
            st.write(f'Task · {model["task"]} | Dataset · {model.get("dataset", "Not provided")}')
            st.write("Supported classes", model.get("classes") or "Not configured")
            st.write("Training", model.get("training_status", "untrained"))
            st.write("Validation", model.get("validation_status", "unvalidated"))
            provenance = model.get("provenance") or {}
            st.markdown("**Model provenance**")
            st.write("Source", provenance.get("source", "Not recorded"))
            st.write("Revision", provenance.get("revision", "Not recorded"))
            st.write("License", provenance.get("license", "Not recorded"))
            st.write("Checkpoint SHA-256", provenance.get("weights_sha256", "Not recorded"))
            st.caption(provenance.get("training_description", "Training provenance not recorded."))
            st.markdown("**Limitations**")
            st.caption(model.get("limitations", "Limitations not documented."))
            metrics, reason = evaluation_record(model)
            if metrics:
                origin = metrics.get("origin")
                if origin == "local" and metrics.get("generated_by"):
                    label = "Recorded local evaluation"
                elif origin == "author_reported":
                    label = "Author-reported evaluation · not locally reproduced"
                else:
                    label = "Evaluation source unverified · not confirmed locally reproduced"
                st.caption(label + " · " + metrics["split"])
                st.write("Dataset", metrics.get("dataset", "Not recorded"))
                st.caption("Source: " + str(metrics.get("generated_by") or metrics.get("source") or "Not recorded"))
                st.dataframe(pd.DataFrame([{"Metric": k, "Value": v} for k, v in metrics["metrics"].items()]),
                             hide_index=True)
            else:
                st.info("No matching evaluation results available.")
                st.caption(reason)
                st.caption("Published model-card metrics, if any, are author-reported. No locally reproduced metrics are shown.")


def _report(registry):
    st.header("Research Report")
    report = {"notice": "Experimental research only. No clinical conclusions.",
              "models": [], "latest_output": None}
    for model in registry["models"]:
        entry = {k: model.get(k) for k in
                 ("id", "name", "task", "dataset", "classes", "training_status",
                  "validation_status", "limitations")}
        metrics = evaluation(model)
        entry["evaluation"] = ({k: metrics.get(k) for k in
                                ("split", "metrics", "dataset", "origin", "generated_by", "source")}
                               if metrics else None)
        report["models"].append(entry)
    result = st.session_state.get("lab_result")
    if result:
        report["latest_output"] = {k: result[k] for k in
                                   ("model_id", "model_name", "task", "findings")}
    content = json.dumps(report, indent=2, ensure_ascii=False)
    st.caption("Export contains model metadata and the latest output, without image bytes or filenames.")
    st.json(report)
    st.download_button("Download research report", content, "medivision_research_report.json",
                       mime="application/json")


def _account_prototype(page):
    """Visual mockup only. Disabled fields never collect credentials."""
    _, center, _ = st.columns([1, 2, 1])
    with center, st.container(border=True):
        st.caption("MEDIVISION AI · INTERFACE PROTOTYPE")
        st.header(page)
        st.write("Welcome to the MediVision AI research workspace." if page == "Login"
                 else "Explore the proposed account setup experience.")
        st.info("Visual prototype only. Fields are disabled and no accounts are created or accessed.")
        st.text_input("Email address", placeholder="you@example.com", disabled=True)
        st.text_input("Password", type="password", placeholder="Password", disabled=True)
        st.button(page, disabled=True, use_container_width=True)
        destination = "Sign Up" if page == "Login" else "Login"
        if st.button(f"Go to {destination}", use_container_width=True):
            st.session_state["_prototype_destination"] = destination
            st.rerun()


def render_page(page, registry, lang, t):
    if page == "Home":
        st.header("Research dashboard")
        cols = st.columns(3)
        for col, title, text in zip(cols, ("Image Lab", "AI Chatbot", "Model Performance"),
                                    ("Run configured local research models.",
                                     "Ask multilingual education questions.",
                                     "Review recorded evaluation metrics.")):
            with col, st.container(border=True):
                st.subheader(title)
                st.write(text)
        st.write("Use the sidebar to open a workspace, report or project information.")
        st.info("No trained models are bundled. Configure local research weights to enable analysis.")
    elif page == "Medical Image Lab":
        _image_lab(registry)
    elif page == "AI Chatbot":
        _chat(lang, t, registry)
    elif page == "Model Performance":
        _performance(registry)
    elif page == "Research Report":
        _report(registry)
    elif page in ("Login", "Sign Up"):
        _account_prototype(page)
    else:
        st.header("About")
        st.write("MediVision AI 2.0 is an experimental research and education dashboard.")
        st.warning("Not a medical device. Do not use its outputs for clinical decisions.")
        st.write("Image inference runs locally on the server. Gemini receives chat text only.")
