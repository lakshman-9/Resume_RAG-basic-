import os
from dotenv import load_dotenv
import streamlit as st

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma

# --- INITIAL SETUP ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Streamlit Page Config
st.set_page_config(page_title="Resume Screener RAG", layout="wide")

# --- UI ELEMENTS ---
BANNER_URL = "inno_image_2.jpg"
st.image(BANNER_URL, use_container_width=False,width =200)

st.title("Resume Filtering RAG System")

# --- CACHED VECTOR STORE INITIALIZATION ---
# This runs ONLY ONCE when the app starts.
@st.cache_resource
def initialize_vector_store():
    resume_folder = r"D:\Downloads\Resumes"
    
    if not os.path.exists(resume_folder):
        st.error(f"Directory not found: {resume_folder}")
        return None

    # 1. Document Loader
    loader = PyPDFDirectoryLoader(resume_folder)
    raw_docs = loader.load()
    
    if not raw_docs:
        st.warning(f"No PDFs found inside the folder: {resume_folder}")
        return None
    
    # 2. Optimized Chunking 
    splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
    chunks = splitter.split_documents(raw_docs)
    
    # 3. Embedding Engine Setup
    embedding = OpenAIEmbeddings(api_key=OPENAI_API_KEY)
    
    # 4. Clearing the Database Without Deleting The Folder.
    # Hook into the existing directory path
    vector_db = Chroma(
        persist_directory='RESUME_RAG',
        embedding_function=embedding
    )
    
    # Wiping old collection records to completely scrub out previous duplicates
    try:
        vector_db.delete_collection()
    except Exception:
        pass  # Skip if the internal database structure doesn't exist yet
        
    # Reinitialize a clean instance over the empty collection space
    vector_db = Chroma(
        persist_directory='RESUME_RAG',
        embedding_function=embedding
    )
    
    # 5. Populate fresh records
    vector_db.add_documents(chunks)
    return vector_db


# Run initialization logic
vector_store = initialize_vector_store()

if vector_store:
    # Build Retrieval Engine
    retriever = vector_store.as_retriever(
        search_type='mmr',
        search_kwargs={'k': 5, 'lambda_mult': 0.7}
    )

    # --- INTERACTIVE QUERY SYSTEM ---
    query = st.text_input('Enter your filtering query (e.g., "Find candidates with 3+ years of Python experience")')
    
    if st.button('Submit Search'): 
        if not query.strip():
            st.warning("Please type a question before submitting.")
        else:
            with st.spinner("Analyzing resumes across your RAG database..."):
                # Fetch related data blocks
                retrieved_docs = retriever.invoke(query)

                context_text = '\n\n'.join(
                    f"['Source File': {chunk.metadata.get('source', 'Unknown')}] \n {chunk.page_content}" 
                    for chunk in retrieved_docs
                )

                # Grounding Strict Instructions Prompt
                prompt = f'''
                You are a professional AI Resume Retrieval Assistant.
                You are provided with resume excerpts retrieved from a vector database. These excerpts are your ONLY source of information.

                Instructions:
                - Read all retrieved excerpts carefully before answering.
                - Base every statement strictly on the provided resume text.
                - Never fabricate or infer missing information.
                - If multiple resumes satisfy the query, list every relevant candidate.
                - If the answer cannot be determined from the retrieved excerpts, respond exactly:
                "I couldn't find sufficient information in the retrieved resumes."

                Response Guidelines:
                - Mention the candidate name or resume filename whenever available.
                - Summarize information rather than copying long passages.
                - Use bullet points when multiple candidates are returned.
                - Keep answers factual and concise.

                Retrieved Resume Context
                ========================
                {context_text}
                ========================

                Question:
                {query}

                Grounded Answer:
                '''

                
                llm = ChatOpenAI(api_key=OPENAI_API_KEY, model='gpt-4o-mini', temperature=0.0)
                results = llm.invoke(prompt)
                
                # Output Results
                st.subheader("Analysis Result")
                st.write(results.content)
                
                # Debug Tool (Allows us to review the chunks sent to the LLM)
                with st.expander("View Retrieved Raw Context Blocks"):
                    st.text(context_text)
else:
    st.info("System waiting for document indexing to resolve before processing inputs.")
