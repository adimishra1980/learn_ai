import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")


client=Groq(api_key=my_api_key)
model="llama-3.3-70b-versatile"


# Rag Intro (how it is used to work)
# step 1: create a knowledge base (kb) with pdf or dict files
knowledge_base={
    "age": "The age of aditya is 22 years.",
    "net_worth": "The net worth of aditya is 1 million dollars.",
}

# step 2: retrieval (make a software that can retrieve the relevant information from the knowledge base)
def retrieve_info(question, knowledge_base):
    question_lower = question.lower()

    if "age" in question_lower:
        return knowledge_base["age"]
    elif "net worth" in question_lower:
        return knowledge_base["net_worth"]
    else:
        return "I don't have information on that topic."



def ask_llm(question):

    context=retrieve_info(question, knowledge_base)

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

    response=client.chat.completions.create(model=model, messages=messages)
    answer=response.choices[0].message.content

    return answer


# question="What is the net worth of aditya?"
# question="How rich is aditya?"

question="how old is aditya?"
print(ask_llm(question))