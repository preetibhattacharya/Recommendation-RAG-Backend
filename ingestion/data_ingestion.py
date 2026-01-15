from langchain_astradb import AstraDBVectorStore
from langchain_community.embeddings import HuggingFaceEmbeddings
from utils.config import ASTRA_DB_API, ASTRA_DB_TOKEN, ASTRA_DB_KEYSPACE

# Initialize embeddings once
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": False}
)

def get_vector_store():
    """
    Connect to AstraDB vector store. Assumes vectors are already ingested.
    """
    vstore = AstraDBVectorStore(
        embedding=embeddings,
        collection_name="Product_Reviews_amazon",
        api_endpoint=ASTRA_DB_API,
        token=ASTRA_DB_TOKEN,
        namespace=ASTRA_DB_KEYSPACE
    )
    return vstore
