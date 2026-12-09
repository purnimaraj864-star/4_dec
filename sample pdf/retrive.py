from load import load_pdf
from  split import split_text
from embed import build_vector_store

def ask(store,question,k=3):
    # Step 1: Retrieve relevant documents
    result = store.similarity_search(question,k=k)
    context=""
    for r in results:
        context+=r.page_context
    return context



if __name__ == "__main__":

    question = "What is the main topic of the document?"
    answer = ask(vector_store, question)
    print(answer)
