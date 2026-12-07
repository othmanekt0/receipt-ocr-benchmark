"""Read-only environment and local model check."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).parent
checks = {}
for name in ("numpy","PIL","pymupdf","streamlit","torch","transformers","sentencepiece","pyarrow"):
    checks[name] = importlib.util.find_spec(name) is not None
for name in ("model.safetensors","config.json","generation_config.json","sentencepiece.bpe.model",
             "tokenizer_config.json","preprocessor_config.json"):
    checks[name] = (ROOT/"results/trocr-v2/checkpoint"/name).is_file()
command = "[Windows.Media.Ocr.OcrEngine,Windows.Foundation,ContentType=WindowsRuntime]::AvailableRecognizerLanguages | ForEach-Object { $_.LanguageTag }"
try:
    process=subprocess.run(["powershell.exe","-NoProfile","-Command",command],
                           capture_output=True,text=True,timeout=30)
    checks["OCR en-US"] = "en-US" in process.stdout
    checks["OCR fr-FR"] = "fr-FR" in process.stdout
except (OSError, subprocess.TimeoutExpired):
    checks["OCR en-US"] = checks["OCR fr-FR"] = False
print(json.dumps(checks,ensure_ascii=False,indent=2))
required = {key:value for key,value in checks.items() if key!="OCR fr-FR"}
sys.exit(0 if all(required.values()) else 1)
