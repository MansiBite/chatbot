"""
Main Streamlit application for PDF Chatbot
"""
import os
import tempfile
import streamlit as st
from dotenv import load_dotenv
from pdf_loader import load_pdf, chunk_documents
from vector_store import PDFVectorStore
from chatbot_agent import ChatbotAgent
from langchain.schema import HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF Chatbot",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chatbot" not in st.session_state:
    st.session_state.chatbot = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_processed" not in st.session_state:
    st.session_state.pdf_processed = False

def initialize_vector_store():
    """Initialize vector store with API keys"""
    pinecone_key = os.getenv("PINECONE_API_KEY")
    google_key = os.getenv("GOOGLE_API_KEY")
    
    if not pinecone_key or not google_key:
        st.error("Please set PINECONE_API_KEY and GOOGLE_API_KEY in your .env file")
        return None
    
    try:
        vector_store = PDFVectorStore(
            pinecone_api_key=pinecone_key,
            google_api_key=google_key
        )
        return vector_store
    except Exception as e:
        st.error(f"Error initializing vector store: {str(e)}")
        return None

def process_pdf(uploaded_file):
    """Process uploaded PDF file"""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        # Load PDF
        st.info("Loading PDF...")
        documents = load_pdf(tmp_path)
        
        # Chunk documents
        st.info("Chunking documents...")
        chunks = chunk_documents(documents)
        
        # Initialize vector store if not already done
        if st.session_state.vector_store is None:
            st.info("Initializing vector store...")
            st.session_state.vector_store = initialize_vector_store()
            if st.session_state.vector_store is None:
                return False
        
        # Add documents to vector store
        st.info("Adding documents to vector store...")
        st.session_state.vector_store.add_documents(chunks)
        
        # Initialize chatbot agent
        st.info("Initializing chatbot...")
        retriever = st.session_state.vector_store.get_retriever(k=4)
        st.session_state.chatbot = ChatbotAgent(
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            retriever=retriever
        )
        
        # Clean up temp file
        os.unlink(tmp_path)
        
        return True
    except Exception as e:
        st.error(f"Error processing PDF: {str(e)}")
        return False

# Sidebar for PDF upload
with st.sidebar:
    st.title("📚 PDF Chatbot")
    st.markdown("---")
    
    st.subheader("Upload PDF")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type="pdf",
        help="Upload a PDF file to chat with"
    )
    
    if uploaded_file is not None:
        if st.button("Process PDF", type="primary"):
            with st.spinner("Processing PDF..."):
                success = process_pdf(uploaded_file)
                if success:
                    st.session_state.pdf_processed = True
                    st.session_state.messages = []  # Clear chat history
                    st.success("PDF processed successfully! You can now start chatting.")
                    st.rerun()
    
    if st.session_state.pdf_processed:
        st.success("✓ PDF Loaded")
        if st.button("Clear Chat History"):
            st.session_state.messages = []
            st.rerun()
    
    st.markdown("---")
    st.markdown("### About")
    st.markdown("""
    This chatbot uses:
    - **Google Generative AI** for embeddings and chat
    - **LangChain** for document processing
    - **LangGraph** for conversation management
    - **Pinecone** as vector database
    """)

# Main chat interface
st.title("💬 Chat with your PDF")

if not st.session_state.pdf_processed:
    st.info("👈 Please upload and process a PDF file using the sidebar to start chatting.")
else:
    # Display chat messages
    for message in st.session_state.messages:
        if isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.write(message.content)
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.write(message.content)
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your PDF..."):
        # Add user message
        user_message = HumanMessage(content=prompt)
        st.session_state.messages.append(user_message)
        
        # Display user message
        with st.chat_message("user"):
            st.write(prompt)
        
        # Get response from chatbot
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = st.session_state.chatbot.invoke(st.session_state.messages)
                    st.write(response)
                    st.session_state.messages.append(AIMessage(content=response))
                except Exception as e:
                    error_msg = f"Error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append(AIMessage(content=error_msg))

