import logging

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain_core.prompts import PromptTemplate

from transformers import pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_vectorstore(index_path="faiss_index"):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore


def load_llm():
    hf_pipeline = pipeline(
        "text-generation",   # ✅ supported in your transformers version
        model="google/flan-t5-small",
        max_new_tokens=200,
        temperature=0.0,
        do_sample=False
    )

    return HuggingFacePipeline(pipeline=hf_pipeline)



def main():
    logger.info("Loading vector store...")
    vectorstore = load_vectorstore()
    retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

    logger.info("Loading LLM...")
    llm = load_llm()

    prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a helpful assistant answering questions based on a document.

Use ONLY the information provided in the context below.
Give a clear and concise answer.
If the answer is not found in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
)


    while True:
        question = input("\nAsk a question (or type 'exit'): ")
        if question.lower() == "exit":
            break

        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)

        final_prompt = prompt.format(
            context=context,
            question=question
        )

        answer = llm.invoke(final_prompt)
        print("\nAnswer:\n", answer)


if __name__ == "__main__":
    main()
