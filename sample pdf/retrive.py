from load import load_pdf
from split import split_text
from embed import built_vector_store


def retrieve(store, question, k=3):
    results = store.similarity_search(question, k=k)
    context = ""
    for r in results:
        context += r.page_content + "\n"
    return context


if __name__ == "__main__":
    store = built_vector_store(split_text(load_pdf("/Users/purnimaraj/Downloads/3rd_Dec/sample pdf/Comprehensive Guide to Common Illnesses & Symptom Reference.pdf")))
    question = input("question: ")
    print(retrieve(store, question))