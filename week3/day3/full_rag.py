import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

import numpy as np
from sentence_transformers import SentenceTransformer

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = Groq(api_key=my_api_key)
groq_model="openai/gpt-oss-120b"


# create a knowledge base like companies documentation or any other documentation that you want to use for retrieval augmented generation (RAG)
documents = [
    "Employees receive 24 days of paid leave per year.",
   
    "Employees work from the office on Tuesday, Wednesday and Thursday. "
    "Monday and Friday are optional work-from-home days.",
   
    "Employees receive Rs 3000 per month for gym reimbursement.",
   
    "Employees can claim Rs 2000 per month for home internet.",
   
    "Employees have a 90 day notice period."
]

# now create embeddings for the documents using the embedding model
document_embeddings = embedding_model.encode(documents) # there will be 5 embeddings(vectors) for 5 documents


# cosine similarity function to find the most relevant document based on the query
def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def retrieve(query_embeddings):
    scores = []

    # calculate cosine_similarity
    for i, document in enumerate(document_embeddings):
        score=cosine_similarity(query_embeddings, document)
        scores.append((score, documents[i]))
    
    # sort(desc)
    scores.sort(reverse=True)

    # return highest score
    return scores[0]


def ask_llm(question, context):

    sys_prompt=f"""
    Answer in one line only. Answer only based on this context. do not make up any information. If the answer is not in the context, say "I don't know". Context: {context}
    """

    system_prompt={
        "role": "system",
        "content": sys_prompt
    }

    message={
        "role": "user",
        "content": question
    }

    messages=[system_prompt, message]

    response=client.chat.completions.create(model=groq_model, messages=messages)
    answer=response.choices[0].message.content

    return answer



query = "How much vacation do I get?"
query_embeddings=embedding_model.encode(query)

score, context=retrieve(query_embeddings)
# print(score)
# print(context)

answer=ask_llm(query, context)
print(answer)