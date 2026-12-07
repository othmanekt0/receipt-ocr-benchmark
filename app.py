import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

from PIL import ImageDraw
import streamlit as st

from receipt import FIELDS, pages, preprocess, recognize_batch
from fields import extract_fields

st.set_page_config(page_title="Extraction de tickets", layout="wide")
st.title("Extraction de tickets de caisse")
st.caption("Une page correspond à un ticket. Contrôlez les champs avant d’exporter.")
upload = st.file_uploader("Image ou PDF scanné", type=["png", "jpg", "jpeg", "pdf", "tiff"])
engine = st.selectbox("Reconnaissance", ["TrOCR affiné sur SROIE", "Windows OCR"])
language = st.selectbox("Langue", ["en-US", "fr-FR"],
                        format_func=lambda x: {"en-US":"Anglais","fr-FR":"Français"}[x])
enhanced = st.checkbox("Améliorer le contraste et redresser l’image")
st.caption("TrOCR est adapté aux tickets anglophones SROIE. Windows OCR détecte les zones de texte.")


@st.cache_resource(show_spinner="Chargement de TrOCR…")
def load_recognizer():
    from trocr_runtime import ReceiptRecognizer
    return ReceiptRecognizer()


@st.cache_data(show_spinner="Lecture du document…", max_entries=4)
def scan(content, name, enhanced, engine, language):
    if engine == "Windows OCR":
        originals = list(pages(content, name))
        prepared = [preprocess(image) if enhanced else image.copy() for image in originals]
        return originals, list(zip(prepared, recognize_batch(prepared, language), strict=True))
    from trocr_runtime import scan_document
    return scan_document(content, name, enhanced, language, load_recognizer())


if upload:
    try:
        originals, recognized = scan(upload.getvalue(), upload.name, enhanced, engine, language)
        if not recognized:
            raise ValueError("Le document ne contient aucune page.")
    except Exception as error:
        st.error(str(error))
        st.stop()
    fingerprint = sha256(upload.getvalue()+f"{engine}{language}{enhanced}".encode()).hexdigest()[:16]
    results = [extract_fields([lines]) for _, lines in recognized]
    saved_key = f"corrections-{fingerprint}"
    saved = st.session_state.setdefault(saved_key, {})

    def save_correction(index, field, widget_key):
        st.session_state[saved_key][f"{index}-{field}"] = st.session_state[widget_key]

    page = st.selectbox("Page du ticket", range(len(results)), format_func=lambda i:str(i+1))
    result = results[page]
    labels = {"commercant":"Commerçant","date":"Date","total_ttc":"Total"}
    for column, field in zip(st.columns(3), FIELDS):
        widget_key=f"{fingerprint}-{page}-{field}"
        column.text_input(labels[field], value=saved.get(f"{page}-{field}",result[field]["value"] or ""),
                          key=widget_key, placeholder="À vérifier", on_change=save_correction,
                          args=(page,field,widget_key))
    field = st.selectbox("Champ à inspecter", FIELDS, format_func=labels.get)
    selected = result[field]
    if selected["candidates"]:
        st.caption("Candidats détectés · "+" / ".join(c["value"] for c in selected["candidates"][:5]))
    image, lines = recognized[page]
    overlay = image.convert("RGB")
    painter = ImageDraw.Draw(overlay)
    evidence = selected["evidence"]
    for candidate in ([evidence] if evidence else selected["candidates"]):
        if candidate["box"]:
            painter.rectangle(candidate["box"], outline="#2563eb", width=3)
    left, right = st.columns(2)
    left.image(originals[page], caption="Document original")
    right.image(overlay, caption="Image analysée et zone de preuve")
    with st.expander("Texte reconnu"):
        st.text("\n".join(line["text"] for line in lines))

    records = []
    for index, automatic in enumerate(results):
        proposed = {f:automatic[f]["value"] or "" for f in FIELDS}
        final = {f:saved.get(f"{index}-{f}",proposed[f]) for f in FIELDS}
        records.append(dict(page=index+1,**final,modifie=final!=proposed,
                            automatique=proposed))
    csv_buffer=StringIO()
    writer=csv.DictWriter(csv_buffer,fieldnames=["page",*FIELDS,"modifie"])
    writer.writeheader()
    for record in records:
        row={k:v for k,v in record.items() if k!="automatique"}
        for key,value in row.items():
            if isinstance(value,str) and value.startswith(("=","+","-","@")):
                row[key]="'"+value
        writer.writerow(row)
    export=dict(document=upload.name,moteur=engine,langue=language,
                pretraitement=enhanced,tickets=records)
    col_csv,col_json=st.columns(2)
    basename=Path(upload.name).stem
    col_csv.download_button("Exporter CSV", csv_buffer.getvalue().encode("utf-8-sig"),
                            file_name=basename+".csv",mime="text/csv")
    col_json.download_button("Exporter JSON",json.dumps(export,ensure_ascii=False,indent=2),
                             file_name=basename+".json",mime="application/json")
