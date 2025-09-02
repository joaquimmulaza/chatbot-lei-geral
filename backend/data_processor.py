import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Carregar variáveis de ambiente do arquivo .env
load_dotenv(dotenv_path="backend/.env")

# Obter a chave da API do Gemini do ambiente
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY não encontrada no arquivo .env")

def process_documents(file_paths: list):
    """
    Processa uma lista de arquivos PDF, cria embeddings e salva um banco de dados vetorial FAISS.

    Args:
        file_paths (list): A lista de caminhos para os arquivos PDF.
    """
    all_documents = []
    for file_path in file_paths:
        print(f"Carregando o PDF de: {file_path}")
        loader = PyPDFLoader(file_path)
        documents = loader.load()
        all_documents.extend(documents)
        print(f"PDF '{file_path}' carregado com sucesso.")

    print("Dividindo o texto em pedaços...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    text_chunks = text_splitter.split_documents(all_documents)
    print(f"Texto dividido em {len(text_chunks)} pedaços.")

    print("Criando embeddings com GoogleGenerativeAIEmbeddings...")
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GEMINI_API_KEY)
    
    print("Criando o banco de dados vetorial FAISS...")
    vector_store = FAISS.from_documents(text_chunks, embeddings)
    print("Banco de dados vetorial criado.")

    print("Salvando o banco de dados vetorial no disco...")
    vector_store.save_local("faiss_index")
    print("Banco de dados vetorial 'faiss_index' salvo com sucesso.")

if __name__ == "__main__":
    file_paths = [
        "backend/pdfs/lei_geral_trabalho.pdf",
        "backend/pdfs/constituicao_angola.pdf",
        "backend/pdfs/lei_do_consumidor.pdf"
    ]
    
    # Verificar se todos os arquivos existem
    all_files_exist = True
    for path in file_paths:
        if not os.path.exists(path):
            print(f"Erro: O arquivo PDF não foi encontrado em '{path}'")
            all_files_exist = False
    
    if all_files_exist:
        process_documents(file_paths)
