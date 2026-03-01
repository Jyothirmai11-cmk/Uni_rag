# rag_fastapi/app/loaders.py
import io
import pandas as pd
import json
from typing import List, Dict, Any
from app.chuncking import chunk_text # type: ignore
from app.utils import get_filetype, now_utc # type: ignore

def load_and_chunk_files(filename: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    filetype = get_filetype(filename)
    text = ""
    if filetype == "pdf":
        from PyPDF2 import PdfReader
        reader = PdfReader(io.BytesIO(file_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif filetype == "docx":
        from docx import Document
        doc = Document(io.BytesIO(file_bytes))
        text = "\n".join([p.text for p in doc.paragraphs])
    elif filetype == "txt" or filetype == "md":
        text = file_bytes.decode("utf-8", errors="ignore")
    elif filetype == "csv":
        df = pd.read_csv(io.BytesIO(file_bytes))
        text = df.to_csv(index=False)
    elif filetype == "xlsx":
        df = pd.read_excel(io.BytesIO(file_bytes))
        text = df.to_csv(index=False)
    elif filetype == "json":
        obj = json.loads(file_bytes.decode("utf-8", errors="ignore"))
        text = json.dumps(obj, indent=2)
    elif filetype == "html":
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(file_bytes, "html.parser")
        text = soup.get_text(separator="\n")
    elif filetype in ["png", "jpg", "jpeg"]:
        try:
            from PIL import Image
            import pytesseract
            image = Image.open(io.BytesIO(file_bytes))
            text = pytesseract.image_to_string(image)
        except ImportError:
            raise RuntimeError("pytesseract and Pillow required for image OCR.")
    else:
        raise RuntimeError(f"Unsupported file type: {filetype}")
    if not text.strip():
        raise RuntimeError("No text extracted from file.")
    chunks = chunk_text(text)
    timestamp = now_utc()
    return [
        {
            "filename": filename,
            "filetype": filetype,
            "timestamp": timestamp,
            "chunk_index": i,
            "text": chunk
        }
        for i, chunk in enumerate(chunks)
    ]