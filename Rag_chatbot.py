from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

try:
    # 1. Load your document
    loader = TextLoader("sample.txt")
    documents = loader.load()
    print(f"Loaded {len(documents)} documents.")
    print("Sample content:", documents[0].page_content[:200])

    # 2. Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # 3. Convert chunks to embeddings
    embeddings = OllamaEmbeddings(model="llama3")
    vectorstore = FAISS.from_documents(chunks, embeddings)

    # 4. Set up Retriever + LLM
    retriever = vectorstore.as_retriever()
    llm = Ollama(model="llama3")
    qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

    print("Setup complete. Starting question loop...")

    # 5. Ask a question loop
    while True:
        query = input("\nAsk a question (or type 'exit'): ")
        if query.lower() == 'exit':
            print("Exiting...")
            break
        answer = qa_chain.run(query)
        print("Answer:", answer)

except Exception as e:
    print("Error occurred:", e)
