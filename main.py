from google import genai
from google.genai import types
import os 
from enum import StrEnum
from dotenv import load_dotenv

load_dotenv()

EMBEDDING_MODEL = "gemin-embedding-001" 
DIMENSIONS = 768

class EmbedingTaskType(StrEnum):
    RETRIEVAL_DOCUMENT = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERY = "RETRIEVAL_QUERY"
    
    ...


def embed(texts : list[str], task_type : EmbedingTaskType):

    with genai.Client(api_key = os.environ.get("gemini_api_key")) as client:
        response = client.models.embed_content(

            model = EMBEDDING_MODEL,
            contents = texts,
            config = types.EmbedContentConfig(
                output_dimensionality = DIMENSIONS,
                task_type = task_type 

            ) 

        )
        return [embedding.values for embedding in response.embeddings]
