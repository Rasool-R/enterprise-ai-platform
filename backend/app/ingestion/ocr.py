"""Pluggable OCR engine interface and Tesseract implementation for scanned pages."""

import io
import shutil
from typing import Protocol

import pytesseract
from PIL import Image


class OcrEngine(Protocol):
    """Interface for extracting text from rendered page images."""

    @property
    def languages(self) -> str: ...

    def is_available(self) -> bool:
        """Return True if the backing OCR engine is installed and callable."""
        ...

    def extract_text(self, image_bytes: bytes) -> str:
        """Run OCR over PNG/JPEG image bytes and return recognized text."""
        ...


class TesseractOcrEngine:
    """Local Tesseract OCR wrapper supporting bilingual English and Persian recognition."""

    def __init__(
        self,
        *,
        languages: str = "eng+fas",
        tesseract_cmd: str | None = None,
    ) -> None:
        self._languages = languages
        self._tesseract_cmd = tesseract_cmd

    @property
    def languages(self) -> str:
        return self._languages

    def is_available(self) -> bool:
        """Check whether the tesseract binary is available on PATH or configured path."""
        binary = self._tesseract_cmd or "tesseract"
        return shutil.which(binary) is not None

    def extract_text(self, image_bytes: bytes) -> str:
        """Recognize text from image bytes using Tesseract with configured languages."""
        if self._tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self._tesseract_cmd

        with Image.open(io.BytesIO(image_bytes)) as img:
            raw_text = pytesseract.image_to_string(img, lang=self._languages)
        return str(raw_text or "")
