from load import load_pdf
from embed import built_vector_store
from retrive import retrive
from split import split_text
from ask import ask 
import time

pdf_path = "sample pdf/Comprehensive Guide to Common Illnesses & Symptom Reference.pdf"
# GOLDEN DATASET
golden_set = [
    {
        "question": "What is the purpose of document loading?",
        "ground_truth": (
            "Document loading extracts text from PDFs and "
            "spreadsheets. Extracting text cleanly is the first "
            "step in building RAG and NLP pipelines."
        ),
        "expected_chunk": (
            "This sample PDF provides structured text for testing "
            "document loaders and text splitters in Python. "
            "Extracting text cleanly from PDFs and spreadsheets "
            "is the first step in building RAG and NLP pipelines."
        )
    },

    {
        "question": (
            "What are the key topics covered in document "
            "loading and text splitting?"
        ),
        "ground_truth": (
            "Loading PDF documents page by page using PyPDF or "
            "LangChain loaders, reading Excel data using pandas "
            "or openpyxl, splitting long documents into "
            "overlapping chunks for embeddings, and preserving "
            "metadata such as source filename and page number."
        ),
        "expected_chunk": (
            "Loading PDF documents page by page using PyPDF or "
            "LangChain loaders. Reading tabular data from Excel "
            "files with pandas or openpyxl. Splitting long "
            "documents into overlapping chunks for embeddings. "
            "Preserving metadata such as source filename and page number."
        )
    },

    {
        "question": (
            "What is the example workflow for document loading "
            "and text splitting?"
        ),
        "ground_truth": (
            "First, load sample.pdf and sample.xlsx. Next, pass "
            "the extracted text into a recursive character text "
            "splitter with chunk size 500 and overlap 50. "
            "Finally, inspect the generated chunks to verify "
            "clean boundaries."
        ),
        "expected_chunk": (
            "First, load sample.pdf and sample.xlsx from the "
            "project directory. Next, pass the extracted text "
            "into a recursive character text splitter with a "
            "chunk size of 500 characters and an overlap of "
            "50 characters. Finally, inspect the generated "
            "chunks to verify clean boundaries."
        )
    }
]

store = built_vector_store(split_text(load_pdf("/Users/anshikagupta/lect_2/sample.pdff/sample.pdf")))

hits, rrs, groundness, correctness, times = [], [], [], [], []
for question, ref_answer, ref_chunk in golden_set:
    start = time.time()
    chunks = retrive(store, question)
    context = "\n\n".join(c.page_content for c in chunks)
    answer = ask(question, context)
    times.append(time.time() - start)
    rank = next((i for i, c in enumerate(chunks , 1) if keyword.lower() in c.page_content.lower()),None)
    hits.append(1 if rank else 0)
    rrs.append(1/rank if rank else 0)
    groundness.append(1 if ref_chunk.lower() in context.lower() else 0)
    correctness.append(1 if ref_answer.lower() in answer.lower() else 0)

    print(f"Question: {question}")
    print(f"Answer: {answer}")
    print(f"Context: {context}")
    print(f"Rank: {rank}")
    print(f"Hits: {hits}")
    print(f"RRS: {rrs}")
    print(f"Groundness: {groundness}")
    print(f"Correctness: {correctness}")
    print(f"Time: {times}")