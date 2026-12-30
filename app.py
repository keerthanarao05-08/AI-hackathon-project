"""MediVision AI — a local medical education demo."""
import streamlit as st
from medvision.dashboard import render_page
from medvision.registry import load_registry

st.set_page_config(page_title="MediVision AI", page_icon="🩺", layout="wide")

COPY = {
    "en": {
        "tag": "MEDICAL EDUCATION STUDIO",
        "title": "MediVision AI 2.0",
        "intro": "A research workspace for medical imaging experiments and education.",
        "notice": "Research and education only. Experimental outputs cannot confirm or exclude disease. Consult a qualified healthcare professional for medical advice.",
        "language": "Language",
        "upload": "Image workspace",
        "upload_help": "Upload an image to view it locally in this session.",
        "file": "Choose a PNG or JPEG image",
        "preview": "Original image · research workspace",
        "error": "This file could not be displayed. Please choose a valid PNG or JPEG image.",
        "chat": "Education chatbot",
        "chat_help": "Ask general health questions. Your chat text is sent to Google Gemini to generate replies. Avoid sharing personal information.",
        "missing_key": "Chat is unavailable until GEMINI_API_KEY is configured on the server. See the README for setup.",
        "chat_error": "The education assistant could not respond right now. Please try again later or ask the project host to check the API configuration.",
        "ask": "Ask a general health education question",
        "clear": "Clear conversation",
        "examples": "Try a topic",
        "topics": ["Hand hygiene", "Sleep", "Hydration", "Blood pressure", "Diabetes", "The heart"],
        "bot": "Education assistant",
        "you": "You",
        "footer": "MediVision AI · Educational prototype",
    },
    "hi": {
        "tag": "चिकित्सा शिक्षा स्टूडियो",
        "title": "MediVision AI",
        "intro": "स्वास्थ्य शिक्षा जानने और चिकित्सा चित्र देखने की एक सरल जगह।",
        "notice": "केवल शिक्षा के लिए। यह ऐप रोगों का निदान या चित्रों की चिकित्सा व्याख्या नहीं कर सकता। चिकित्सा सलाह के लिए योग्य स्वास्थ्यकर्मी से संपर्क करें।",
        "language": "भाषा",
        "upload": "चित्र कार्यक्षेत्र",
        "upload_help": "इस सत्र में देखने के लिए चित्र अपलोड करें। कोई चिकित्सा विश्लेषण नहीं किया जाता।",
        "file": "PNG या JPEG चित्र चुनें",
        "preview": "चित्र पूर्वावलोकन · कोई निदान नहीं",
        "error": "चित्र नहीं खुल सका। कृपया सही PNG या JPEG चुनें।",
        "chat": "शिक्षा चैटबॉट",
        "chat_help": "सामान्य स्वास्थ्य प्रश्न पूछें। उत्तर के लिए चैट का पाठ Google Gemini को भेजा जाता है। व्यक्तिगत जानकारी साझा न करें।",
        "missing_key": "चैट के लिए सर्वर पर GEMINI_API_KEY सेट करना होगा। README में निर्देश देखें।",
        "chat_error": "अभी उत्तर नहीं मिल सका। बाद में फिर प्रयास करें या ऐप संचालक से API सेटिंग जाँचने को कहें।",
        "ask": "सामान्य स्वास्थ्य शिक्षा का प्रश्न पूछें",
        "clear": "बातचीत साफ करें",
        "examples": "कोई विषय चुनें",
        "topics": ["हाथ की सफाई", "नींद", "पानी", "रक्तचाप", "मधुमेह", "हृदय"],
        "bot": "शिक्षा सहायक",
        "you": "आप",
        "footer": "MediVision AI · शैक्षिक प्रोटोटाइप",
    },
    "te": {
        "tag": "వైద్య విద్యా స్టూడియో",
        "title": "MediVision AI",
        "intro": "ఆరోగ్య విద్యను తెలుసుకోవడానికి, వైద్య చిత్రాలను చూడడానికి ఒక సులభమైన స్థలం.",
        "notice": "విద్య కోసం మాత్రమే. ఈ యాప్ వ్యాధులను నిర్ధారించదు, చిత్రాలను వైద్యపరంగా విశ్లేషించదు. వైద్య సలహా కోసం అర్హత కలిగిన వైద్య నిపుణులను సంప్రదించండి.",
        "language": "భాష",
        "upload": "చిత్రాల విభాగం",
        "upload_help": "ఈ సెషన్‌లో చూడటానికి చిత్రం అప్‌లోడ్ చేయండి. వైద్య విశ్లేషణ జరగదు.",
        "file": "PNG లేదా JPEG చిత్రం ఎంచుకోండి",
        "preview": "చిత్ర ప్రివ్యూ · నిర్ధారణ లేదు",
        "error": "చిత్రాన్ని తెరవలేకపోయాం. సరైన PNG లేదా JPEG ఎంచుకోండి.",
        "chat": "విద్యా చాట్‌బాట్",
        "chat_help": "సాధారణ ఆరోగ్య ప్రశ్నలు అడగండి. సమాధానాల కోసం చాట్ పాఠ్యం Google Geminiకి పంపబడుతుంది. వ్యక్తిగత సమాచారం పంచుకోవద్దు.",
        "missing_key": "చాట్ కోసం సర్వర్‌లో GEMINI_API_KEY సెట్ చేయాలి. READMEలో సూచనలు చూడండి.",
        "chat_error": "ప్రస్తుతం సమాధానం అందలేదు. మళ్లీ ప్రయత్నించండి లేదా యాప్ నిర్వాహకుడిని API సెట్టింగ్‌లు తనిఖీ చేయమని అడగండి.",
        "ask": "సాధారణ ఆరోగ్య విద్యా ప్రశ్న అడగండి",
        "clear": "సంభాషణ తొలగించండి",
        "examples": "ఒక విషయం ఎంచుకోండి",
        "topics": ["చేతుల పరిశుభ్రత", "నిద్ర", "నీరు", "రక్తపోటు", "మధుమేహం", "గుండె"],
        "bot": "విద్యా సహాయకుడు",
        "you": "మీరు",
        "footer": "MediVision AI · విద్యా నమూనా",
    },
}

st.markdown("""
<style>
.block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 2rem;}
.hero {background: linear-gradient(115deg,#103b50 0%,#086c78 65%,#16a39a 100%);
 color: white; padding: 2.5rem 2.7rem; border-radius: 24px; position: relative;
 overflow: hidden; display: flex; align-items: center; justify-content: space-between; gap: 1rem;
 box-shadow: 0 10px 28px #0a586326;}
.hero .eyebrow {font-size: .76rem; letter-spacing: .19em; font-weight: 700; color: #a9f1df;}
.hero h1 {font-size: clamp(2.3rem,5vw,4rem); line-height: 1.12; margin: .55rem 0; color: white;}
.hero p {font-size: 1.08rem; margin: .5rem 0 0; color: #d7f6f2; max-width: 42rem;}
.hero svg {width: 170px; flex-shrink: 0; opacity: .85;}
.notice {margin: 1.1rem 0; background: #fff5dc; border-left: 4px solid #bd861d;
 color: #65460c; padding: .9rem 1.15rem; border-radius: 10px; font-size: .94rem;}
.footer {border-top: 1px solid #cfe1e1; margin-top: 2rem; padding-top: 1rem; color: #52717a; font-size: .85rem;}
@media(max-width: 650px) {.hero {padding: 1.6rem;} .hero svg {display:none;}}
</style>
""", unsafe_allow_html=True)

language_name = st.selectbox("Language / भाषा / భాష", ["English", "हिन्दी", "తెలుగు"])
lang = {"English": "en", "हिन्दी": "hi", "తెలుగు": "te"}[language_name]
t = COPY[lang]

st.markdown(f"""
<section class="hero">
  <div><div class="eyebrow">{t["tag"]}</div><h1>{t["title"]}</h1><p>{t["intro"]}</p></div>
  <svg viewBox="0 0 160 160" aria-hidden="true">
    <circle cx="80" cy="80" r="68" fill="none" stroke="#b8f5e8" stroke-width="1" opacity=".5"/>
    <circle cx="80" cy="80" r="55" fill="#ffffff" opacity=".10"/>
    <path d="M80 112 L48 80 C27 57 58 37 80 60 C102 37 133 57 112 80 Z" fill="#b8f5e8" opacity=".9"/>
    <path d="M37 81 H63 L72 65 L83 98 L94 78 H124" fill="none" stroke="#087382" stroke-width="4" stroke-linejoin="round" stroke-linecap="round"/>
  </svg>
</section>
<div class="notice"><strong>⚠</strong> {t["notice"]}</div>
""", unsafe_allow_html=True)

if "_prototype_destination" in st.session_state:
    st.session_state["dashboard_page"] = st.session_state.pop("_prototype_destination")

page = st.sidebar.radio(
    "Research dashboard",
    ["Home", "Medical Image Lab", "AI Chatbot", "Model Performance", "Research Report", "About", "Login", "Sign Up"],
    key="dashboard_page",
)
try:
    registry = load_registry()
except (OSError, ValueError, TypeError):
    st.error("The model registry could not be loaded. Check model_registry.json.")
    st.stop()

render_page(page, registry, lang, t)
st.markdown('<div class="footer">MediVision AI 2.0 · Research and education</div>', unsafe_allow_html=True)

