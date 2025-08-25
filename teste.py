import os
from pathlib import Path
import shutil
from typing import Set        
import time
import pytesseract
from PIL import Image

def extract_text_from_file(file_path: str) -> str:
    print(f"Extraindo texto de: {file_path}...")
    file_extension = os.path.splitext(file_path)[1].lower()
    if file_extension in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
        try:
            with Image.open(file_path) as img:
                return pytesseract.image_to_string(img, lang='por+eng')
        except Exception as e:
            print(f"Erro ao processar imagem {file_path}: {e}")
            return ""
    elif file_extension == '.pdf':
        try:
            from pdf2image import convert_from_path
        except ImportError:
            raise ImportError("pdf2image não instalado. Poppler também é necessário.")
        
        full_text = ""
        try:
            images = convert_from_path(file_path)
            for i, image in enumerate(images):
                page_text = pytesseract.image_to_string(image, lang='por')
                full_text += page_text + "\n\n"
            return full_text
        except Exception as e:
            print(f"Erro ao processar PDF {file_path}: {e}")
            return ""
    return ""


if __name__ == "__main__":
    print(extract_text_from_file("data/EBOOK_Formulacoes_Ormona_FINAL_MAR23 (1).pdf"))