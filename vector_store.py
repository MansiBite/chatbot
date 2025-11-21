"""
Pinecone vector store integration
"""
from pinecone import Pinecone, ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.schema import Document
from typing import List, Optional


class PDFVectorStore:
    def __init__(self, pinecone_api_key: str, google_api_key: str, index_name: str = "pdf-chatbot"):
        self.pinecone_api_key = pinecone_api_key
        self.google_api_key = google_api_key
        self.index_name = index_name
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=google_api_key
        )
        # Google's embedding-001 model produces 768-dimensional vectors
        self.embedding_dimension = 768
        self.pinecone = Pinecone(api_key=pinecone_api_key)
        self.vector_store = None
        self._initialize_index()
    
    def _initialize_index(self):
        """Initialize or connect to Pinecone index"""
        # Check if index exists
        existing_indexes = [index.name for index in self.pinecone.list_indexes()]
        
        if self.index_name not in existing_indexes:
            # Create new index
            self.pinecone.create_index(
                name=self.index_name,
                dimension=self.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
            print(f"Created new Pinecone index: {self.index_name}")
        else:
            print(f"Using existing Pinecone index: {self.index_name}")
        
        # Connect to the index
        self.vector_store = PineconeVectorStore.from_existing_index(
            index_name=self.index_name,
            embedding=self.embeddings,
        )
    
    def add_documents(self, documents: List[Document], namespace: Optional[str] = None):
        """Add documents to the vector store"""
        if namespace:
            # Note: PineconeVectorStore supports namespaces
            self.vector_store.add_documents(documents)
        else:
            self.vector_store.add_documents(documents)
        print(f"Added {len(documents)} documents to vector store")
    
    def get_retriever(self, k: int = 4):
        """Get a retriever for similarity search"""
        return self.vector_store.as_retriever(search_kwargs={"k": k})
    
    def delete_all(self):
        """Delete all vectors from the index"""
        index = self.pinecone.Index(self.index_name)
        index.delete(delete_all=True)
        print(f"Deleted all vectors from index: {self.index_name}")

