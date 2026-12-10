
import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate


# 1. Load environment variables
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")


# 2. Streamlit UI
st.set_page_config(
    page_title="RAG Application - PDF Question Answering",
    page_icon="📚"
)

st.title("📚 RAG Application - PDF Question Answering")
st.write("Upload a PDF and ask questions from the document.")


# 3. Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# 4. Process PDF
if uploaded_file is not None:

    pdf_path = "temp.pdf"

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.success("PDF uploaded successfully!")

    try:

        # 5. Load PDF
        with st.spinner("Loading PDF..."):

            loader = PyPDFLoader(pdf_path)
            documents = loader.load()

        st.write(f"Pages loaded: {len(documents)}")

        # 6. Check extracted text
        total_text = ""

        for i, doc in enumerate(documents):

            page_text = doc.page_content.strip()

            total_text += page_text + "\n"

            st.write(
                f"Page {i + 1}: {len(page_text)} characters extracted"
            )

            print(
                f"Page {i + 1} preview:",
                page_text[:200]
            )

        if not documents or not total_text.strip():

            st.error(
                "No text could be extracted from this PDF. "
                "It may be a scanned PDF. OCR is required."
            )

            st.info(
                "Try uploading a PDF where you can select and copy text."
            )

            st.stop()

        # 7. Split documents into chunks
        with st.spinner("Splitting document into chunks..."):

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            chunks = text_splitter.split_documents(documents)

        st.write(f"Total chunks generated: {len(chunks)}")

        if not chunks:

            st.error("Text splitting failed. No chunks generated.")

            st.stop()

        # 8. Create embeddings
        with st.spinner("Creating embeddings..."):

            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            test_embedding = embeddings.embed_query("Hello world")

        st.success(
            f"Embeddings created! Dimension: {len(test_embedding)}"
        )

        # 9. Create FAISS vector database
        with st.spinner("Creating FAISS vector database..."):

            vectorstore = FAISS.from_documents(
                chunks,
                embeddings
            )

        st.success("FAISS vector database created successfully!")

        # 10. Ask question
        question = st.text_input(
            "Ask a question about your PDF:"
        )

        if question:

            if not GROQ_API_KEY:

                st.error(
                    "GROQ_API_KEY not found. "
                    "Please check your .env file."
                )

                st.stop()

            # 11. Similarity search
            with st.spinner("Searching document..."):

                retrieved_docs = vectorstore.similarity_search(
                    question,
                    k=5
                )

            # 12. Create context
            context = "\n\n".join(
                [doc.page_content for doc in retrieved_docs]
            )

            # 13. Create LLM
            llm = ChatGroq(
                model="openai/gpt-oss-20b",
                temperature=0.1,
                api_key=GROQ_API_KEY
            )

            # 14. Create prompt
            prompt = ChatPromptTemplate.from_template(
                """
                You are a helpful AI assistant.

                Answer the question using ONLY the
                information provided in the context.

                If the answer is not available in the context,
                say "I don't know based on the document."

                Context:
                {context}

                Question:
                {question}

                Answer:
                """
            )

            # 15. Generate answer
            with st.spinner("Generating answer..."):

                final_prompt = prompt.format(
                    context=context,
                    question=question
                )

                response = llm.invoke(final_prompt)

            # 16. Display answer
            st.subheader("Answer")
            st.write(response.content)

            # 17. Display retrieved context
            with st.expander("View Retrieved Context"):

                for i, doc in enumerate(retrieved_docs):

                    st.write(f"### Retrieved Chunk {i + 1}")

                    st.write(doc.page_content)

                    page_num = doc.metadata.get("page")

                    if isinstance(page_num, int):
                        st.write(f"Page: {page_num + 1}")
                    else:
                        st.write("Page: Unknown")

    except Exception as e:

        st.error(f"An error occurred: {str(e)}")
