from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore

file_path = "./adobePs.pdf"

# pdf loader
loader = PyPDFLoader(file_path=file_path)
docs = loader.load()

# text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
split_docs = text_splitter.split_documents(documents=docs)

# embeddings
embeddings = OllamaEmbeddings(
    model="qwen3-embedding:latest",
    dimensions=1024,
)

# storing the embeddings
# vector_store = QdrantVectorStore.from_documents(
#     embedding=embeddings,
#     documents=split_docs,
#     url="http://localhost:6333",
#     collection_name="learning_langchain_1",
# )


# print(f"==============injection done================")

# accessng the embeddings
retriver = QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_langchain_1",
    embedding=embeddings
)

# selection of the chunks
query = input("what is the user query: ")
relevant_chunks = retriver.similarity_search(
    query=query
)

# print(f"relevat chunks->>>>>>>{relevant_chunks}")




# LLM part here 
from ollama import chat
from ollama import ChatResponse


SYSTEM_PROMPT = f"""
You are a helpfull AI assistant who responds based on the available context

Context = {relevant_chunks}
"""
response: ChatResponse = chat(
    model='qwen2.5:3b',
    messages=[
        {'role':'system','content':SYSTEM_PROMPT},
        {'role': 'user','content': query},
    ],
)
print(response['message']['content'])
# or access fields directly from the response object
print(response.message.content)