import os
import time
import shutil
from typing import Set

import pytesseract
from PIL import Image
from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter,RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAI

from config import (
    PROCESS_DIR, DATA_DIR, VECTOR_DB_DIR, LOG_FILE, 
    EMBEDDING_MODEL_NAME, API_HOST, API_PORT, GEMINI_MODEL_NAME
)

API_BASE_URL = f"http://{API_HOST}:{API_PORT}"

from dotenv import load_dotenv
load_dotenv()
INTERNAL_API_KEY = os.getenv("INTERNAL_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

import requests

def get_processed_files() -> Set[str]:
    if not LOG_FILE.exists():
        return set()
    with open(LOG_FILE, 'r') as f:
        return set(line.strip() for line in f)

def mark_file_as_processed(filename: str):
    with open(LOG_FILE, 'a') as f:
        f.write(filename + '\n')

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

def format_text_with_gemini(raw_text: str) -> str:
    """
    Usa a API do Gemini para limpar e estruturar o texto extraído.
    """
    if not GOOGLE_API_KEY:
        print("⚠️  Aviso: GOOGLE_API_KEY não encontrada no .env. Pulando a formatação com LLM.")
        return raw_text
    
    try:
        print("Formatando texto com a API do Gemini...")
        llm = GoogleGenerativeAI(model=GEMINI_MODEL_NAME, temperature=0.1)
        
        prompt = """
        Você é um especialista em processamento de documentos para sistemas de RAG. Sua tarefa é limpar e estruturar o texto a seguir, que foi extraído via OCR e pode conter erros. Formate a saída usando Markdown para máxima clareza e legibilidade, preparando-o para ser dividido em chunks e vetorizado.

        **Instruções:**
        1.  Remova ruídos como cabeçalhos, rodapés e números de página repetitivos.
        2.  Corrija erros óbvios de OCR (ex: palavras quebradas, caracteres estranhos, junção de palavras).
        3.  Organize o conteúdo em seções lógicas usando títulos (##), listas (*) e negrito (**).
        4.  Mantenha toda a informação original e factual, apenas melhore a sua estrutura.
        5.  Sua saída deve ser APENAS o texto formatado em Markdown, sem nenhum preâmbulo, comentário ou explicação como "Aqui está o texto formatado:".

        **Texto Bruto para Formatar:**
        ---
        {document_text}
        ---
        """
        
        formatted_prompt = prompt.format(document_text=raw_text)
        response = llm.invoke(formatted_prompt)
        
        print("✅ Texto formatado com sucesso pelo Gemini.")
        return response
    except Exception as e:
        print(f"❌ Erro ao chamar a API do Gemini: {e}")
        print("   Continuando o processo com o texto bruto original.")
    
        return raw_text
    
def process_and_ingest(file_path: Path):
    """
    Processa um único arquivo: extrai, formata com LLM, cria chunks, embeddings e adiciona ao DB.
    """
    print(f"\n--- Processando arquivo: {file_path.name} ---")
    
    raw_text = extract_text_from_file(str(file_path))
    if not raw_text or not raw_text.strip():
        print(f"Nenhum texto extraído de {file_path.name}. Pulando.")
        return

    print(raw_text)
    formatted_text = format_text_with_gemini(raw_text)
    print(formatted_text)

    print("Dividindo o texto com a abordagem híbrida (Markdown + Recursivo)...")

    headers_to_split_on = [
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on, 
        strip_headers=False
    )
    md_header_splits = markdown_splitter.split_text(formatted_text)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=150
    )

    docs = text_splitter.split_documents(md_header_splits)

    print(f"Texto dividido em {len(docs)} chunks finais (semânticos e de tamanho controlado).")

    print("Gerando perguntas hipotéticas para cada chunk...")
    if GOOGLE_API_KEY:
        llm_for_questions = GoogleGenerativeAI(model=GEMINI_MODEL_NAME, temperature=0.5)
        
        for i, doc in enumerate(docs):
            hypothetical_questions = generate_hypothetical_questions(doc.page_content, llm_for_questions)
            
            if hypothetical_questions:
                questions_str = "\n".join(hypothetical_questions)
                
                doc.page_content += f"\n\nPerguntas Relevantes:\n{questions_str}"
                doc.metadata['hypothetical_questions'] = questions_str
                print(f"  -> Adicionadas {len(hypothetical_questions)} perguntas ao chunk {i+1}.")

                time.sleep(1) 
    else:
        print("  -> Pulando a geração de perguntas (GOOGLE_API_KEY não encontrada).")


    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vector_db = Chroma(persist_directory=str(VECTOR_DB_DIR), embedding_function=embeddings)
    vector_db.add_documents(docs)
    print(f"Chunks de '{file_path.name}' adicionados ao banco de dados vetorial.")

    mark_file_as_processed(file_path.name)
    shutil.move(str(file_path), str(DATA_DIR / file_path.name))
    print(f"Arquivo '{file_path.name}' movido para a pasta de processados e logado.")

    trigger_api_reload()

def trigger_api_reload():
    """
    Envia uma requisição POST para a API para forçar o recarregamento
    do banco de dados vetorial em memória.
    """
    reload_url = f"{API_BASE_URL}/reload-db"
    
    if not INTERNAL_API_KEY:
        print("❌ Erro Crítico: A variável de ambiente INTERNAL_API_KEY não foi encontrada.")
        print("   O worker não pode notificar a API para recarregar os dados.")
        return

    print(f"Notificando a API em {reload_url} para recarregar os recursos...")
    
    headers = {"X-API-Key": INTERNAL_API_KEY}

    try:
        response = requests.post(reload_url, headers=headers, timeout=30)
        response.raise_for_status() 
        print("✅ Sucesso! A API recarregou os dados.")
        print(f"   Resposta da API: {response.json()}")
    except requests.exceptions.HTTPError as http_err:
        print(f"❌ Erro HTTP ao tentar notificar a API: {http_err}")
        print(f"   Status Code: {response.status_code}")
        if response.status_code == 403:
            print("   (Erro 403: Acesso Proibido. Verifique se a INTERNAL_API_KEY está correta.)")
        print(f"   Resposta do servidor: {response.text}")
    except requests.exceptions.ConnectionError as conn_err:
        print(f"❌ Erro de Conexão: Não foi possível se conectar à API em {reload_url}.")
        print("   Verifique se a API FastAPI está em execução e acessível pelo worker.")
    except Exception as e:
        print(f"❌ Um erro inesperado ocorreu: {e}")

def main():
    """
    Função principal do worker. Fica em loop, vigiando a pasta 'to_process'.
    """
    print("🚀 Worker iniciado. Vigando a pasta 'to_process'...")
    while True:
        files_to_process = [f for f in PROCESS_DIR.iterdir() if f.is_file()]
        
        if not files_to_process:
            time.sleep(10)
            continue

        for file_path in files_to_process:
            try:
                process_and_ingest(file_path)
            except Exception as e:
                print(f"❌ Erro fatal ao processar {file_path.name}: {e}")

def generate_hypothetical_questions(chunk_text: str, llm) -> list[str]:
    """Usa uma LLM para gerar perguntas que o chunk de texto responderia."""
    prompt = f"""
    Com base no seguinte trecho de texto, gere 3 perguntas diferentes e específicas que seriam perfeitamente respondidas por ele.
    Retorne apenas as perguntas, uma por linha. Não adicione números ou marcadores.

    Texto:
    ---
    {chunk_text}
    ---
    """
    try:
        response = llm.invoke(prompt)
        questions = [q.strip() for q in response.split('\n') if q.strip()]
        return questions
    except Exception as e:
        print(f"  -> Erro ao gerar perguntas hipotéticas: {e}")
        return []
    
if __name__ == "__main__":
    main()