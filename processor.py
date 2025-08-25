import os
import pytesseract
from PIL import Image
from dotenv import load_dotenv
from typing import List, Set

# Importações do LangChain
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.docstore.document import Document
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAI
from langchain.chains.question_answering import load_qa_chain
import google.api_core.exceptions
from langchain.prompts import PromptTemplate

# --- CONFIGURAÇÃO E CONSTANTES ---
load_dotenv()

# Diretórios e arquivos de controle
DATA_DIRECTORY = "data"
PERSIST_DIRECTORY = "vector_db"
PROCESSED_FILES_LOG = "processed_files.log"
GEMINI_MODEL = "gemini-1.5-flash-latest" # Modelo mais rápido e econômico

# --- FUNÇÕES AUXILIARES ---

def test_gemini_api_key():
    """Verifica se a chave de API do Google Gemini está funcionando."""
    print("--- Testando a chave de API do Gemini ---")
    try:
        llm = GoogleGenerativeAI(model=GEMINI_MODEL)
        llm.invoke("Olá! Responda 'OK' se você estiver funcionando.")
        print("✅ Chave de API do Gemini está funcionando corretamente.\n")
        return True
    except google.api_core.exceptions.PermissionDenied as e:
        print("❌ ERRO: Permissão negada. Verifique sua chave de API do Google Gemini.")
        print(f"   Detalhe: {e}")
        return False
    except Exception as e:
        print(f"❌ ERRO: Ocorreu um problema ao testar a chave de API: {e}")
        return False

def get_processed_files() -> Set[str]:
    """Lê o log de arquivos já processados e retorna um conjunto de nomes de arquivos."""
    if not os.path.exists(PROCESSED_FILES_LOG):
        return set()
    with open(PROCESSED_FILES_LOG, 'r') as f:
        # Usamos .strip() para remover possíveis linhas em branco ou espaços
        return set(line.strip() for line in f)

def mark_file_as_processed(filename: str):
    """Adiciona o nome de um arquivo ao log de processados."""
    with open(PROCESSED_FILES_LOG, 'a') as f:
        f.write(filename + '\n')

# A função extract_text_from_file continua a mesma do código anterior.
# (Vou omiti-la aqui para ser breve, mas ela deve estar no seu script)
def extract_text_from_file(file_path: str) -> str:
    """Extrai texto de um arquivo (PDF ou imagem) usando OCR se necessário."""
    print(f"Iniciando extração de texto do arquivo: {file_path}...")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"O arquivo {file_path} não foi encontrado.")
    file_extension = os.path.splitext(file_path)[1].lower()
    if file_extension in ['.png', '.jpg', '.jpeg', '.tiff', '.bmp']:
        try:
            with Image.open(file_path) as img:
                return pytesseract.image_to_string(img, lang='por+eng')
        except Exception as e:
            print(f"Erro ao processar a imagem {file_path}: {e}")
            return ""
    elif file_extension == '.pdf':
        try:
            from pdf2image import convert_from_path
        except ImportError:
            raise ImportError("A biblioteca 'pdf2image' é necessária. Instale com 'pip install pdf2image' e garanta que o Poppler esteja instalado.")
        print("Processando PDF (convertendo páginas para imagem para OCR)...")
        full_text = ""
        try:
            images = convert_from_path(file_path)
            for i, image in enumerate(images):
                print(f"  Lendo página {i+1}...")
                page_text = pytesseract.image_to_string(image, lang='por+eng')
                full_text += page_text + "\n\n"
            print("Extração de texto do PDF concluída.")
            return full_text
        except Exception as e:
            print(f"Erro ao processar o PDF {file_path}: {e}")
            return ""
    else:
        print(f"Formato de arquivo '{file_extension}' não suportado.")
        return ""


def process_new_files_and_update_db(new_files: List[str], db):
    """Processa uma lista de novos arquivos, extrai o texto e o adiciona ao DB."""
    all_texts = []
    processed_for_this_run = []

    for filename in new_files:
        file_path = os.path.join(DATA_DIRECTORY, filename)
        text = extract_text_from_file(file_path)
        if text and text.strip():
            all_texts.append(text)
            processed_for_this_run.append(filename)
        else:
            print(f"AVISO: Nenhum texto extraído de '{filename}'. Pulando.")

    if not all_texts:
        return db, False # Retorna o DB original e indica que nada foi adicionado

    print("\n--- Atualizando o Pipeline RAG com novos documentos ---")
    
    # 1. Quebrar os novos textos em pedaços (chunks)
    print("1. Dividindo os novos textos em chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = []
    for text in all_texts:
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            docs.append(Document(page_content=chunk))

    print(f"   Total de {len(docs)} novos chunks a serem adicionados.")

    # 2. Adicionar os novos documentos ao banco de dados vetorial existente
    if docs:
        print("2. Adicionando novos chunks ao ChromaDB...")
        db.add_documents(docs)
        print("   Novos documentos adicionados com sucesso.")
        
        # 3. Marcar arquivos como processados APENAS se foram adicionados com sucesso
        for filename in processed_for_this_run:
            mark_file_as_processed(filename)
            print(f"   Arquivo '{filename}' marcado como processado.")
        
        return db, True # Retorna o DB atualizado e indica que houve adição
    
    return db, False

# A função ask_question foi levemente modificada para usar o novo modelo

def ask_question(retriever, question: str):
    """Faz uma pergunta ao pipeline RAG, garantindo que a resposta seja em português."""
    if not retriever:
        print("Retriever não está pronto. Não é possível fazer a pergunta.")
        return

    print(f"\n[PERGUNTA]: {question}")
    relevant_docs = retriever.invoke(question)
    
    # --- INÍCIO DA MODIFICAÇÃO ---

    # 1. Definimos o nosso template de prompt com instruções claras em português.
    prompt_template = """Use os seguintes trechos de contexto para responder à pergunta no final.
    Se você não sabe a resposta, apenas diga que não sabe, não tente inventar uma resposta.
    Você não deve falar que está recebendo informações de um documento, apenas responda seguindo as instruções.
    Responda exclusivamente em português do Brasil.

    Contexto:
    {context}

    Pergunta: {question}

    Resposta útil:"""

    # 2. Criamos o objeto PromptTemplate
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )

    # 3. Preparamos o LLM 
    llm = GoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.2)
    
    # 4. Criamos a cadeia de QA, passando nosso prompt customizado para o parâmetro 'chain_prompt'
    chain = load_qa_chain(llm, chain_type="stuff", prompt=PROMPT)
    
    # --- FIM DA MODIFICAÇÃO ---
    
    print("Gerando resposta com base nos documentos...")
    response = chain.invoke({"input_documents": relevant_docs, "question": question})
    
    print("\n[RESPOSTA]:")
    print(response['output_text'])


# --- EXECUÇÃO PRINCIPAL ---
if __name__ == "__main__":
    # PASSO 0: Testar a API antes de tudo
    if not test_gemini_api_key():
        exit() # Encerra o script se a chave não for válida

    # PASSO 1: Identificar arquivos novos
    if not os.path.exists(DATA_DIRECTORY):
        os.makedirs(DATA_DIRECTORY)
        print(f"Diretório '{DATA_DIRECTORY}' criado. Coloque seus arquivos lá.")

    processed_files = get_processed_files()
    all_files_in_data = os.listdir(DATA_DIRECTORY)
    
    # Filtra apenas arquivos suportados e que não foram processados
    supported_extensions = ['.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.bmp']
    new_files = [
        f for f in all_files_in_data 
        if f not in processed_files and os.path.splitext(f)[1].lower() in supported_extensions
    ]

    # PASSO 2: Inicializar embeddings e carregar/criar o ChromaDB
    print("\n--- Carregando modelo de Embeddings ---")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    print(f"--- Carregando/Inicializando Banco de Dados Vetorial de '{PERSIST_DIRECTORY}' ---")
    db = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    
    # PASSO 3: Processar arquivos novos (se houver)
    if new_files:
        print(f"\nEncontrados {len(new_files)} novos arquivos para processar: {new_files}")
        db, updated = process_new_files_and_update_db(new_files, db)
    else:
        print("\nNenhum arquivo novo para processar. O banco de dados está atualizado.")

    # PASSO 4: Preparar o retriever e iniciar o Q&A
    print("\n--- Preparando o sistema para perguntas ---")
    retriever = db.as_retriever()
    
    # Loop de perguntas ou perguntas de exemplo
    ask_question(retriever, "Qual é o nome do ativo principal mencionado no documento?")
    ask_question(retriever, "Qual a dosagem recomendada para uso tópico?")
    ask_question(retriever, "Quais as vantagens desse ativo?")
    ask_question(retriever, "Quais as desvantagens desse ativo?")
    ask_question(retriever, "Quem deve usar esse ativo?")
    ask_question(retriever, "Quem não deve usar esse ativo?")