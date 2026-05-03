import os
os.chdir("../")

from langchain.document_loaders import PyPDFLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

##extract load pdf files
def load_pdf_files(pdf_dir):
    #loader class is pypdfloader and it will load all the pdf files in the directory and subdirectory
    #glob is used to specify the pattern of the files to be loaded, in this case we are loading all the pdf files in the directory and subdirectory
    #when we put the directoruy path, it will load all the pdf files in that directory and subdirectory and return a list of documents
    loader = DirectoryLoader(pdf_dir, glob="**/*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    return documents

extracted_data = load_pdf_files("data")


#to get the necessary data from the extracted data, we can use the following code
from langchain.schema import Document #this will help us to create a document object which will be used to store the extracted data

def minimal_data_extraction(extracted_data):
    minimal_data: list[Document] = []
    for doc in extracted_data:
        src = doc.metadata.get("source", "")
        minimal_data.append(Document(page_content=doc.page_content, metadata={"source": src}))
    return minimal_data

minimal_data = minimal_data_extraction(extracted_data)

#split the documnets into chunks
def text_splitter(minimal_data):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    split_data = text_splitter.split_documents(minimal_data)
    return split_data


#now we are going to use the embeddings models to convert the text into vectors and then we will use the vector store to store the vectors 
#and then we will use the vector store to perform similarity search and then we will use the similarity search to find the relevant documents for the query and
#then we will use the relevant documents to answer the query.

from langchain.embeddings import HuggingFaceEmbeddings

def download_embeddings():
    """
    This function will download the embeddings model and
    return the embeddings model object which can be used to convert the text into vectors.
    """
    model = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings_model = HuggingFaceEmbeddings(model_name=model)
    return embeddings_model

embeddings_model = download_embeddings()


from dotenv import load_dotenv
import os
load_dotenv()


from pinecone import Pinecone
pinecode_api_key = os.getenv("PINECONE_API_KEY")
ps = Pinecone(api_key=pinecode_api_key)


from pinecone import ServerlessSpec
index_name = "system-design-chatbot"

if not ps.has_index(index_name):
    ps.create_index(
        name=index_name,
        dimension=384, #dimension of the embeddings model which is 384 for sentence-transformers/all-MiniLM-L6-v2
        metric="cosine", #similarity metric to be used for similarity search
        spec=ServerlessSpec(cloud="aws", region="us-east-1") #specification of the index, we can use standard or high-memory depending on the size of the data and the number of queries we want to perform
        )
    
pc = ps.Index(index_name)


from langchain_pinecone import PineconeVectorStore

"""
This function will create the vector store and return the vector store object which can be used to perform similarity search.
"""
vector_store = PineconeVectorStore.from_documents(
    documents=split_data,
    embedding=embeddings_model,
    index_name=index_name,
)

retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 10})

retriever_doc = retriever.invoke("what is the horizontal scaling?")


import os
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="llama-3.1-8b-instant",  # free and fast
    groq_api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.3,
)


from langchain_core.prompts import ChatPromptTemplate

system_prompt = (
    "you are a system design expert and you have knowledge about the system design concepts "
    "you have read the following documents and you have to answer the question based on the information provided in the documents and your knowledge about the system design concepts"
    "please make sure that you provide the answer in a concise manner and provide the source of the information as well"
    "\n\n"
    "{context}" # ← placeholder where your RAG documents get injected
)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),  ## ← role: instructions + retrieved context
        ("human", "{input}"),    ## ← role: the actual user question
    ]
)



from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

question_ans_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)
rag_pipeline = create_retrieval_chain(retriever, question_ans_chain)








