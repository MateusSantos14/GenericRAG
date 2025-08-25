# app.py
import streamlit as st
import requests
from config import API_HOST, API_PORT

# URL da nossa API backend
API_URL = f"http://{API_HOST}:{API_PORT}"

# --- Configuração da Página ---
st.set_page_config(page_title="Farmácia RAG", layout="wide")
st.title("🔬 Assistente de Ativos Farmacêuticos")

# --- Colunas para a UI ---
col1, col2 = st.columns(2)

# --- Coluna da Esquerda: Upload de Documentos ---
with col1:
    st.header("📚 Adicionar Novos Documentos")
    uploaded_file = st.file_uploader(
        "Selecione um arquivo PDF ou imagem para adicionar à base de conhecimento.",
        type=['pdf', 'png', 'jpg', 'jpeg']
    )

    if uploaded_file is not None:
        if st.button("Processar Arquivo"):
            with st.spinner("Enviando arquivo para o servidor..."):
                files = {'file': (uploaded_file.name, uploaded_file, uploaded_file.type)}
                try:
                    response = requests.post(f"{API_URL}/upload", files=files)
                    if response.status_code == 200:
                        st.success(f"✅ Sucesso! {response.json()['message']}")
                    else:
                        st.error(f"❌ Erro no upload: {response.text}")
                except requests.exceptions.ConnectionError:
                    st.error("❌ Não foi possível conectar à API. Verifique se ela está rodando.")


# --- Coluna da Direita: Perguntas e Respostas ---
with col2:
    st.header("💬 Pergunte sobre os Ativos")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Exibe o histórico do chat
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input do usuário
    prompt = st.chat_input("Qual a dosagem usual do ativo?")
    if prompt:
        # Adiciona a pergunta do usuário ao histórico e exibe
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Envia a pergunta para a API e exibe a resposta
        with st.chat_message("assistant"):
            with st.spinner("Pensando..."):
                try:
                    payload = {"question": prompt}
                    response = requests.post(f"{API_URL}/ask", json=payload)
                    
                    if response.status_code == 200:
                        answer = response.json()['answer']
                        st.markdown(answer)
                        # Adiciona a resposta do assistente ao histórico
                        st.session_state.messages.append({"role": "assistant", "content": answer})
                    else:
                        st.error(f"Erro ao perguntar: {response.text}")
                except requests.exceptions.ConnectionError:
                     st.error("❌ Não foi possível conectar à API. Verifique se ela está rodando.")