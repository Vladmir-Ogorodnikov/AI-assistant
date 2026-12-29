from google import genai
from google.genai import types
from openai import OpenAI
import os 
from enum import StrEnum
from dotenv import load_dotenv
from pathlib import Path
import psycopg
from pgvector import register_vector, Vector

load_dotenv()

EMBEDDING_MODEL = "jina-embeddings-v5.1-omni-small"
DIMENSIONS = 768
BASE_URL = "https://api.jina.ai/v1"

class EmbedingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "retrieval.passage"
    RETRIEVAL_QUERY = "retrieval.query"
    
    ...

def embed(texts : list[str], task_type : EmbedingTaskType) -> list[list[float]]:

    with OpenAI(api_key = os.environ.get("JINA_API_KEY"), base_url = BASE_URL) as client:
        response = client.embeddings.create(

            model = EMBEDDING_MODEL,
            input = texts,
            encoding_format = "float",
            dimensions = DIMENSIONS,
            extra_body = {"task" : task_type}

        )
    return response.data

result = embed(["Вова пишет код"], "retrieval.passage")
print(result)


def indexing_document():
    paths = (Path(__file__).resolve().parent() / "data" / "docs").glob("*.md")

    docs_text = [path.read_text() for path in paths]

    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    embedding vector({DIMENSIONS}) NOT NULL   
                
                     )  
        """)
        
        register_vector(conn)

        vectors = embed(docs_text, task_type = "retrieval.passage")

        for text, vector in zip(docs_text, vector):
            conn.execute("""
            INSERT INTO chunks (content, embedding)
            VALUES (%s, %s)             
        """, (text, Vector(vector)))


def search(question : str, top_k : int):

    with psycopg.connect(DATABASE_URL) as conn:

        register_vector(conn)

        question_vector = Vector(embed([question], task_type = "retrieval.query"))

        conn.execute("""
        SELECT id, content, embedding <=> %s as distance
        FROM chunks         
        ORDER BY distance 
        LIMIT %s                            
        """, (question_vector, top_k))

        #возвращает максимально близкие вектора к вектору question_vector
