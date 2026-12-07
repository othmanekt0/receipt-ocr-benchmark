from PIL import ImageDraw
import streamlit as st

from receipt import FIELDS, VARIANTS, extract, pages, preprocess, recognize_batch

st.set_page_config(page_title="OCR de tickets", layout="wide")
st.title("Extraction de données de tickets")

upload = st.file_uploader("Photo ou PDF scanné", type=["png", "jpg", "jpeg", "pdf", "tiff"])
variant = st.selectbox("Variante", list(VARIANTS), index=2)
engine = st.selectbox("Reconnaissance du texte", ["TrOCR affiné sur SROIE", "Windows OCR"])
language = st.selectbox("Langue des tickets", ["en-US", "fr-FR"],
                        format_func=lambda code: {"en-US": "Anglais", "fr-FR": "Français"}[code])
st.caption("TrOCR est adapté aux tickets anglophones SROIE. Les zones de texte sont détectées par Windows OCR.")


@st.cache_resource(show_spinner="Chargement du modèle TrOCR…")
def load_recognizer():
    from trocr_runtime import ReceiptRecognizer
    return ReceiptRecognizer()


if upload:
    enhanced, spatial = VARIANTS[variant]

    @st.cache_data(show_spinner="Reconnaissance du document…", max_entries=8)
    def scan(content, name, enhanced, engine, language):
        if engine == "Windows OCR":
            originals = list(pages(content, name))
            prepared = [preprocess(image) if enhanced else image.copy() for image in originals]
            return originals, list(zip(prepared, recognize_batch(prepared, language), strict=True))
        from trocr_runtime import scan_document
        return scan_document(content, name, enhanced, language, load_recognizer())

    try:
        originals, recognized = scan(upload.getvalue(), upload.name, enhanced, engine, language)
        result = extract([lines for _, lines in recognized], spatial)
    except Exception as error:
        st.error(str(error))
        st.stop()

    for column, field in zip(st.columns(3), FIELDS):
        column.metric(field.replace("_", " ").capitalize(), result[field]["value"] or "À vérifier")

    field = st.selectbox("Champ à inspecter", FIELDS)
    selected = result[field]
    evidence = selected["evidence"]
    if evidence is None and selected["candidates"]:
        st.write("Valeurs candidates", [item["value"] for item in selected["candidates"]])
    page = st.selectbox("Page", range(len(originals)),
                        index=evidence["page"] if evidence else 0, format_func=lambda i: str(i + 1))
    prepared, lines = recognized[page]
    overlay = prepared.convert("RGB")
    painter = ImageDraw.Draw(overlay)
    visible = [evidence] if evidence else selected["candidates"]
    for candidate in visible:
        if candidate["page"] == page and candidate["box"]:
            painter.rectangle(candidate["box"], outline="#2563eb", width=4)

    original_column, ocr_column = st.columns(2)
    original_column.image(originals[page], caption="Original")
    ocr_column.image(overlay, caption="Image analysée")
    with st.expander("Texte reconnu par l’OCR"):
        st.text("\n".join(line["text"] for line in lines))
