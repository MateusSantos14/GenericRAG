# api.py
import shutil
from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from dotenv import load_dotenv
import os

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import GoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain.chains.question_answering import load_qa_chain

from config import PROCESS_DIR, VECTOR_DB_DIR, EMBEDDING_MODEL_NAME, GEMINI_MODEL_NAME

load_dotenv()
app = FastAPI(title="RAG API")

embeddings = None
vector_db = None
retriever = None
qa_chain = None
llm = None


API_KEY = os.getenv("INTERNAL_API_KEY", "uma-chave-secreta-muito-forte") 
api_key_header = APIKeyHeader(name="X-API-Key")

def get_api_key(api_key: str = Security(api_key_header)):
    if api_key == API_KEY:
        return api_key
    else:
        raise HTTPException(status_code=403, detail="Chave de API inválida ou ausente.")

# --- Lógica de Carregamento ---

def load_resources():
    """
    Função para carregar (ou recarregar) todos os recursos necessários.
    AGORA USANDO O MULTI-QUERY RETRIEVER.
    """
    global embeddings, vector_db, retriever, qa_chain, llm
    
    try:
        print("Carregando recursos de RAG...")
        if embeddings is None:
            print("Carregando modelo de embeddings...")
            embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        
        print("Carregando banco de dados vetorial...")
        vector_db = Chroma(persist_directory=str(VECTOR_DB_DIR), embedding_function=embeddings)
        
        if llm is None:
            print("Carregando o modelo LLM (Gemini)...")
            llm = GoogleGenerativeAI(model=GEMINI_MODEL_NAME, temperature=0.2)
        
        print("Preparando o Multi-Query Retriever...")

        base_retriever = vector_db.as_retriever(search_kwargs={"k": 7})


        retriever = MultiQueryRetriever.from_llm(
            retriever=base_retriever, llm=llm
        )

        if qa_chain is None:
            print("Preparando a cadeia de QA...")

            prompt_template = """Use os seguintes trechos de contexto para responder à pergunta.
                ### Regras Estritas:
                1.  Baseie-se APENAS no Contexto: Responda exclusivamente com informações contidas no texto do contexto abaixo. Não use conhecimento externo.
                2.  Seja Direto: Forneça a resposta específica para a pergunta do usuário.
                3.  Não Invente Informação: Se a resposta não estiver explicitamente no contexto, diga apenas: "A informação solicitada não foi encontrada nos documentos fornecidos."
                4.  Idioma: Responda sempre em português do Brasil.

                ### Contexto:
                {context}

                ### Pergunta:
                {question}

                ### Resposta Útil:"""
            PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
            qa_chain = load_qa_chain(llm, chain_type="stuff", prompt=PROMPT)
        
        print("✅ Recursos de RAG prontos para uso.")
        return True
    except Exception as e:
        print(f"❌ Erro ao inicializar os modelos: {e}")
        vector_db = retriever = qa_chain = None
        return False

@app.on_event("startup")
def on_startup():
    load_resources()

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    source_documents_summary: list[str]

class UploadResponse(BaseModel):
    filename: str
    message: str

@app.post("/reload-db", summary="Recarrega o banco de dados vetorial")
async def reload_database(api_key: str = Depends(get_api_key)):
    """
    Força o recarregamento do banco de dados vetorial a partir do disco.
    Isso deve ser chamado pelo worker após a atualização do DB.
    """
    print("Recebida solicitação para recarregar o banco de dados...")
    success = load_resources()
    if success:
        return {"message": "Banco de dados e modelos recarregados com sucesso."}
    else:
        raise HTTPException(status_code=500, detail="Falha ao recarregar o banco de dados e modelos.")

@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    file_path = PROCESS_DIR / file.filename
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    
    return {
        "filename": file.filename,
        "message": "Arquivo recebido e enfileirado para processamento."
    }

@app.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    if not qa_chain or not retriever:
        raise HTTPException(status_code=503, detail="Serviço indisponível: a cadeia de QA não foi inicializada.")

    question = request.question
    print(f"Recebida pergunta: {question}")
    
    try:
        relevant_docs = retriever.invoke(question)
        response = qa_chain.invoke({"input_documents": relevant_docs, "question": question})
        summary = [doc.page_content[:150] + "..." for doc in relevant_docs]
        return {"answer": response['output_text'], "source_documents_summary": summary}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Erro ao processar a pergunta: {e}")

@app.get("/")
def read_root():
    return {"status": "API RAG está no ar!"}