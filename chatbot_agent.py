"""
LangGraph agent for chatbot conversation management
"""
from typing import TypedDict, List
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema import HumanMessage, AIMessage, BaseMessage
from langchain.schema.runnable import RunnablePassthrough
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema.output_parser import StrOutputParser
from langgraph.graph import StateGraph, END


class ChatState(TypedDict):
    messages: List[BaseMessage]


class ChatbotAgent:
    def __init__(self, google_api_key: str, retriever):
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-pro",
            google_api_key=google_api_key,
            temperature=0.7
        )
        self.retriever = retriever
        self._build_graph()
    
    def _create_retrieval_chain(self):
        """Create a retrieval-augmented generation chain"""
        # Contextualize question prompt
        contextualize_q_system_prompt = """Given a chat history and the latest user question \
        which might reference context in the chat history, formulate a standalone question \
        which can be understood without the chat history. Do NOT answer the question, \
        just reformulate it if needed and otherwise return it as is."""
        
        contextualize_q_prompt = ChatPromptTemplate.from_messages([
            ("system", contextualize_q_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])
        
        contextualize_q_chain = contextualize_q_prompt | self.llm | StrOutputParser()
        
        def contextualized_question(input: dict):
            if input.get("chat_history"):
                return contextualize_q_chain.invoke(input)
            else:
                return input["question"]
        
        # QA prompt
        qa_system_prompt = """You are an assistant for question-answering tasks. \
        Use the following pieces of retrieved context to answer the question. \
        If you don't know the answer, just say that you don't know. \
        Use three sentences maximum and keep the answer concise.\
        
        {context}"""
        
        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", qa_system_prompt),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question}"),
        ])
        
        # Create the chain
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        def retrieve_context(input_dict):
            question = input_dict["question"]
            docs = self.retriever.get_relevant_documents(question)
            return {
                "context": format_docs(docs),
                "question": question,
                "chat_history": input_dict.get("chat_history", []),
            }
        
        retrieval_chain = (
            {
                "question": RunnablePassthrough() | contextualized_question,
                "chat_history": lambda x: x.get("chat_history", []),
            }
            | retrieve_context
            | qa_prompt
            | self.llm
            | StrOutputParser()
        )
        
        return retrieval_chain
    
    def _build_graph(self):
        """Build the LangGraph conversation graph"""
        retrieval_chain = self._create_retrieval_chain()
        
        def chatbot_node(state: ChatState):
            """Process user message and generate response"""
            messages = state["messages"]
            last_message = messages[-1]
            
            # Extract chat history (excluding last message)
            chat_history = messages[:-1] if len(messages) > 1 else []
            
            # Get response from retrieval chain
            response_text = retrieval_chain.invoke({
                "question": last_message.content,
                "chat_history": chat_history,
            })
            
            return {"messages": [AIMessage(content=response_text)]}
        
        # Build the graph
        workflow = StateGraph(ChatState)
        workflow.add_node("chatbot", chatbot_node)
        workflow.set_entry_point("chatbot")
        workflow.add_edge("chatbot", END)
        
        self.graph = workflow.compile()
    
    def invoke(self, messages: List[BaseMessage]):
        """Invoke the chatbot with messages"""
        result = self.graph.invoke({"messages": messages})
        return result["messages"][-1].content

