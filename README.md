# PDF Chatbot

A simple chatbot application that allows you to upload PDF documents and chat with them using Google Generative AI, LangChain, LangGraph, and Pinecone vector database.

## Features

- 📄 Upload and process PDF documents
- 💬 Chat with your PDF documents using natural language
- 🔍 Semantic search using vector embeddings
- 🧠 Conversation management with LangGraph
- ☁️ Vector storage with Pinecone

## Prerequisites

- Python 3.8 or higher
- Pinecone API key ([Get one here](https://www.pinecone.io/))
- Google Generative AI API key ([Get one here](https://makersuite.google.com/app/apikey))

## Installation

1. Clone or download this repository

2. Install the required dependencies:
```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the root directory:
   - Copy `env_template.txt` to `.env`
   - Or manually create a `.env` file

4. Edit the `.env` file and add your API keys:
```
PINECONE_API_KEY=your_pinecone_api_key_here
GOOGLE_API_KEY=your_google_api_key_here
```

## Usage

1. Run the Streamlit application:
```bash
streamlit run app.py
```

2. Open your browser and navigate to the URL shown in the terminal (usually `http://localhost:8501`)

3. Upload a PDF file using the sidebar

4. Click "Process PDF" to load and index the document

5. Start chatting with your PDF!

## How it Works

1. **PDF Processing**: When you upload a PDF, it's loaded and split into smaller chunks
2. **Vector Embeddings**: Each chunk is converted into a vector embedding using Google's embedding model
3. **Vector Storage**: Embeddings are stored in Pinecone for fast similarity search
4. **Retrieval**: When you ask a question, relevant chunks are retrieved from Pinecone
5. **Generation**: The retrieved context is used along with your question to generate a response using Google's Gemini model
6. **Conversation**: LangGraph manages the conversation flow and context

## Project Structure

```
.
├── app.py                 # Main Streamlit application
├── pdf_loader.py          # PDF loading and chunking utilities
├── vector_store.py        # Pinecone vector store integration
├── chatbot_agent.py       # LangGraph chatbot agent
├── requirements.txt       # Python dependencies
├── env_template.txt      # Environment variables template
└── README.md             # This file
```

## Troubleshooting

- **"Please set PINECONE_API_KEY and GOOGLE_API_KEY"**: Make sure your `.env` file exists and contains valid API keys
- **Pinecone index errors**: The first run will create a new Pinecone index automatically
- **Memory issues with large PDFs**: Try reducing the chunk size in `pdf_loader.py`

## License

This project is open source and available for personal and commercial use.

