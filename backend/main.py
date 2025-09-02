import os
import logging
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.output_parsers.base import BaseOutputParser
from langchain_community.vectorstores import FAISS

# Configurar logging
logging.basicConfig(level=logging.INFO)

# Carregar variáveis de ambiente
import os
from pathlib import Path

# Determinar o caminho absoluto do arquivo .env
current_dir = Path(__file__).parent
env_path = current_dir / ".env"

logging.info(f"Tentando carregar arquivo .env em: {env_path}")
logging.info(f"Arquivo .env existe: {env_path.exists()}")

# Tentar múltiplas abordagens para carregar o .env
success = False

# Abordagem 1: Caminho específico
if env_path.exists():
    success = load_dotenv(dotenv_path=str(env_path))
    logging.info(f"Load_dotenv com caminho específico: {success}")

# Abordagem 2: Busca automática
if not success:
    success = load_dotenv()
    logging.info(f"Load_dotenv com busca automática: {success}")

# Abordagem 3: Carregar manualmente
if not success and env_path.exists():
    with open(env_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#') and '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip().strip('"\'')
                os.environ[key] = value
    logging.info("Carregamento manual do .env concluído")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
logging.info(f"Valor da GEMINI_API_KEY: {GEMINI_API_KEY[:10] if GEMINI_API_KEY else 'None'}...")

if GEMINI_API_KEY:
    logging.info("Chave da API do Gemini carregada com sucesso.")
else:
    logging.error("Chave da API do Gemini não encontrada no arquivo .env")
    logging.error(f"Variáveis disponíveis: {list(os.environ.keys())}")
    raise ValueError("GEMINI_API_KEY não encontrada no arquivo .env")

# Instância do FastAPI
app = FastAPI()

# Adicionar middleware CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Permite todas as origens
    allow_credentials=True,
    allow_methods=["*"],  # Permite todos os métodos
    allow_headers=["*"],  # Permite todos os cabeçalhos
)

# Modelo de dados para a requisição
class Query(BaseModel):
    query: str

# Parser personalizado para melhorar a formatação das respostas
class EnhancedOutputParser(BaseOutputParser):
    """Parser personalizado para formatar e limpar as respostas do chatbot."""
    
    def parse(self, text: str) -> str:
        """Processa e formata a resposta do modelo."""
        # Remove espaços extras e quebras de linha desnecessárias
        cleaned_text = text.strip()
        
        # Garante que não há múltiplas quebras de linha consecutivas
        import re
        cleaned_text = re.sub(r'\n\n+', '\n\n', cleaned_text)
        
        # Garante formatação consistente para citações
        # Procura por padrões de citação e os padroniza
        citation_patterns = [
            (r'(fonte|Fonte|FONTE)\s*:\s*', 'Fonte: '),
            (r'(artigo|Artigo|ARTIGO)\s+(\d+)', r'Artigo \2'),
        ]
        
        for pattern, replacement in citation_patterns:
            cleaned_text = re.sub(pattern, replacement, cleaned_text)
        
        return cleaned_text
    
    @property
    def _type(self) -> str:
        return "enhanced_output_parser"

# Variável global para o banco de dados vetorial
vector_store = None

# Função para carregar a base de conhecimento
async def load_knowledge_base():
    global vector_store
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=GEMINI_API_KEY)
        vector_store = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        logging.info("Banco de dados vetorial 'faiss_index' carregado com sucesso.")
    except Exception as e:
        logging.error(f"Erro ao carregar o banco de dados vetorial: {e}")
        vector_store = None

# Carregar a base de dados na inicialização
@app.on_event("startup")
async def startup_event():
    await load_knowledge_base()

# Rota de teste
@app.get("/")
def read_root():
    return {"message": "Bem-vindo à API de perguntas e respostas sobre a Lei Geral do Trabalho!"}

# Rota principal para perguntas
@app.post("/ask")
async def ask_question(query: Query):
    if vector_store is None:
        return {"error": "A base de conhecimento não está carregada. Verifique os logs do servidor."}

    retriever = vector_store.as_retriever()
    model = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GEMINI_API_KEY)

    # 1. Cadeia para reescrever a pergunta
    rephrase_template = """
    Reescreva a seguinte pergunta para que ela possa ser usada para buscar informações em uma base de conhecimento.
    A pergunta deve ser completa e detalhada.
    
    Pergunta original: {question}
    
    Pergunta reescrita:
    """
    rephrase_prompt = PromptTemplate.from_template(rephrase_template)
    rephrase_chain = rephrase_prompt | model | StrOutputParser()

    # 2. Cadeia RAG principal
    rag_template = """
    Você é um assistente especializado em legislação angolana, com foco na Lei Geral do Trabalho, Lei do Consumidor e Constituição de Angola.
    
    INSTRUÇÕES IMPORTANTES:
    1. RESPONDA SEMPRE EM PORTUGUÊS de forma clara e profissional.
    
    2. ANÁLISE DE CONTEXTO: Primeiro, analise cuidadosamente se o contexto fornecido está relacionado à pergunta feita. 
       - Se o contexto NÃO se relacionar claramente com a pergunta, responda: "Não tenho informações sobre isso no contexto fornecido."
       - Se o contexto for relevante, use-o para gerar uma resposta completa e precisa.
    
    3. CITAÇÃO OBRIGATÓRIA: Quando usar informações do contexto, SEMPRE cite a fonte no final da resposta:
       - Se for de um artigo específico, mencione: "Fonte: Artigo [número] da [nome da lei]"
       - Se for de um documento geral, mencione: "Fonte: [nome do documento]"
       - Exemplo: "Fonte: Artigo 15º da Lei Geral do Trabalho" ou "Fonte: Constituição de Angola"
    
    4. SOLICITAÇÕES DE SIMPLIFICAÇÃO: Se a pergunta contém pedidos como "explica mais sobre isso", "em palavras simples", "simplifica", "pode explicar melhor":
       - Forneça uma explicação mais acessível e didática
       - Use linguagem simples e exemplos práticos quando apropriado
       - Mantenha a precisão jurídica mas torne compreensível para leigos
    
    5. ESTRUTURA DA RESPOSTA:
       - Seja direto e objetivo
       - Use parágrafos curtos e bem organizados
       - Destaque pontos importantes quando necessário
    
    Contexto disponível:
    {context}

    Pergunta do usuário:
    {question}

    Sua resposta (seguindo todas as instruções acima):
    """
    rag_prompt = PromptTemplate.from_template(rag_template)

    # A busca de contexto usa a pergunta reescrita, mas a pergunta final é a original.
    rag_chain = (
        RunnableParallel(
            context=(lambda x: x['question']) | rephrase_chain | retriever,
            question=(lambda x: x['question'])
        )
        | rag_prompt
        | model
        | EnhancedOutputParser()
    )
    
    # Invocar a cadeia combinada com a pergunta original
    response = rag_chain.invoke({"question": query.query})
    
    return {"answer": response}
