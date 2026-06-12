import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(raw_text):
    text_splitter = CharacterTextSplitter(separator="\n", chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(raw_text)
    return chunks

def get_vectore_stroe(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")
    vectorstore = Chroma.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore
    
def main():
    load_dotenv()
    st.set_page_config(page_title="PDF Q&A Chatbot", page_icon=":books")
    st.header("Chat with PDF Document.")
    st.text_input("Ask a question about your documents:")
    
    with st.sidebar:
        st.subheader("Your Documents.")
        pdf_docs =st.file_uploader("Upload your PDFs here and click on 'Process' ", accept_multiple_files=True, type=["pdf"])
        if st.button("Process"):
            with st.spinner("Processing"):
                #get pdf text
                raw_text  = get_pdf_text(pdf_docs)
                ### st.write(raw_text)
            
                #get the text chunks
                text_chunks = get_text_chunks(raw_text)
                ### st.write(text_chunks)
            
                #create vector store
                vectorstore = get_vectore_stroe(text_chunks)
                ### st.write(vectorstore)
            

if __name__== '__main__':
    main()