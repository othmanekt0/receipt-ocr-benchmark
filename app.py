from PIL import ImageDraw
import streamlit as st

from receipt import FIELDS, VARIANTS, extract, pages, read_page

st.set_page_config(page_title="OCR de tickets", layout="wide")
st.title("Extraction de données de tickets")

upload = st.file_uploader("Photo ou PDF scanné", type=["png", "jpg", "jpeg", "pdf", "tiff"])
variant = st.selectbox("Variante", list(VARIANTS), index=3)
if upload:
    enhanced, spatial = VARIANTS[variant]

    @st.cache_data(show_spinner="Reconnaissance du document…", max_entries=8)
    def scan(content, name, enhanced):
        originals = list(pages(content, name))
        recognized = [read_page(image, enhanced) for image in originals]
        return originals, recognized

    try:
        originals, recognized = scan(upload.getvalue(), upload.name, enhanced)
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
                        index=evidence["page"] if evidence else 0, format_func=lambda i: i + 1)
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
