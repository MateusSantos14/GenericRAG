import os
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from config import VECTOR_DB_DIR, EMBEDDING_MODEL_NAME
from pprint import pprint

if not os.path.exists(VECTOR_DB_DIR):
    print(f"❌ Erro: Diretório do banco de dados vetorial não encontrado em '{VECTOR_DB_DIR}'")
    print("   Certifique-se de que o worker já processou pelo menos um arquivo.")
    exit()

print("--- Iniciando Teste de Recuperação ---")

print(f"Carregando modelo de embeddings: {EMBEDDING_MODEL_NAME}...")
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

print(f"Carregando banco de dados vetorial de: {VECTOR_DB_DIR}...")
vector_db = Chroma(persist_directory=str(VECTOR_DB_DIR), embedding_function=embeddings)

test_query = "Qual a melhor composição para dores e inflamação?"
print(f"\nBuscando por documentos similares a: '{test_query}'")


try:
    retrieved_docs = vector_db.similarity_search_with_score(test_query, k=5)

    print(f"\n--- Resultados da Recuperação (os {len(retrieved_docs)} chunks mais relevantes) ---")

    if not retrieved_docs:
        print("❌ Nenhum documento foi recuperado. O banco de dados pode estar vazio ou o texto não foi indexado corretamente.")
    else:
        for i, (doc, score) in enumerate(retrieved_docs):
            print(f"\n[ Documento {i+1} | Score de Similaridade: {score:.4f} ]")
            print("-" * 30)
            pprint(doc.page_content)
            print("-" * 30)

except Exception as e:
    print(f"\n❌ Ocorreu um erro durante a busca: {e}")

print("\n--- Teste de Recuperação Concluído ---")