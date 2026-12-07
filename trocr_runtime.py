"""Automatic Windows text localization followed by fine-tuned TrOCR recognition."""
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from receipt import bounds, pages, preprocess, recognize_batch

CHECKPOINT = Path(__file__).parent / "results" / "trocr-v2" / "checkpoint"


class ReceiptRecognizer:
    def __init__(self, checkpoint=CHECKPOINT):
        checkpoint = Path(checkpoint)
        if not (checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(f"Checkpoint TrOCR absent : {checkpoint}")
        torch.set_num_threads(4)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = TrOCRProcessor.from_pretrained(checkpoint, local_files_only=True, use_fast=False)
        self.model = VisionEncoderDecoderModel.from_pretrained(checkpoint, local_files_only=True)
        self.model.to(self.device).eval()

    def recognize(self, image, detected_lines):
        regions = []
        for line in detected_lines:
            box = bounds(line["words"])
            if box and box[2] > box[0] and box[3] > box[1]:
                regions.append(box)
        results = []
        for start in range(0, len(regions), 32):
            boxes = regions[start:start + 32]
            crops = [np.asarray(image.crop(box).convert("RGB").resize(
                (384, 384), Image.Resampling.BICUBIC)) for box in boxes]
            pixels = torch.from_numpy(np.stack(crops)).to(self.device).permute(0, 3, 1, 2).float()
            pixels = pixels.div_(127.5).sub_(1)
            mixed = torch.autocast("cuda", dtype=torch.bfloat16) if (
                self.device == "cuda" and torch.cuda.is_bf16_supported()
            ) else nullcontext()
            with torch.inference_mode(), mixed:
                tokens = self.model.generate(pixel_values=pixels, num_beams=1,
                                             max_new_tokens=64, do_sample=False, use_cache=True)
            texts = self.processor.batch_decode(tokens, skip_special_tokens=True)
            for text, box in zip(texts, boxes, strict=True):
                results.append(dict(text=text, words=[dict(text=text, box=box)]))
        return results


def scan_document(content, filename, enhanced=False, language="en-US", recognizer=None):
    originals = list(pages(content, filename))
    prepared = [preprocess(image) if enhanced else image.copy() for image in originals]
    # Windows OCR resizes these images and returns coordinates in that resized frame.
    detections = recognize_batch(prepared, language)
    recognized = [
        (image, recognizer.recognize(image, lines) if recognizer else lines)
        for image, lines in zip(prepared, detections, strict=True)
    ]
    return originals, recognized
