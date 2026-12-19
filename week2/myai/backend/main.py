import json
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from groq import Groq
from pydantic import BaseModel, Field, ConfigDict
from pypdf import PdfReader

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API key in not available")

client=Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"

app = FastAPI()


#parse resume
def get_response_format(model_class, schema_name):
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema_name,
            "strict": True,
            "schema": model_class.model_json_schema()
        }
    }

class SchemaModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class Experience(SchemaModel):
    company: str | None
    role: str | None
    duration: str | None
    description: str | None
    skills_used: list[str]

class Resume(SchemaModel):
    name: str | None
    email: str | None
    phone: str | None
    total_experience_years: float | None

    skills: list[str]
    experiences: list[Experience]
    education: list[str]
    projects: list[str]
    certifications: list[str]

resume_schema = Resume.model_json_schema()


def parse_resume(resume_text):
    system_prompt = f"""
    You are an expert resume parser.

    Extract information from the resume based on its meaning,
    not only based on exact section headings.

    Different resumes may use different headings.

    For example:
    - Experience
    - Professional Experience
    - Work History
    - Employment
    - Internships

    These may all contain relevant experience.

    Skills may also appear in the skills section, work experience,
    internships or projects.

    Return ONLY valid JSON matching this schema:

    {resume_schema}

    Important rules:

    1. Do not invent information.
    2. If a value is not available, return null.
    3. If a list has no information, return an empty list.
    4. Include internships inside experiences.
    5. Extract skills mentioned across the entire resume.
    """
    user_prompt = f"""
    Parse the following resume:

    {resume_text}
    """
    message_system={
        "role" : "system",
        "content" : system_prompt
    }
    message_user={
        "role" : "user",
        "content" : user_prompt
    }
    messages=[message_system, message_user]
    response_format = get_response_format(
        Resume, "resume"
    )
    response=client.chat.completions.create(model=model, messages=messages, response_format=response_format)
    raw_output = response.choices[0].message.content
    data = json.loads(raw_output)
    resume = Resume(**data)
    return resume


#pdf extraction
def read_pdf(file_path: Path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text.strip()


# chat with ai
class ChatRequest(SchemaModel):
    question: str

def ask_ai(question: str, resume: Resume):

    system_prompt = f"""
    You are an AI assistant representing a job candidate.
    Below is everything you know about the candidate.

    {resume.model_dump_json(indent=2)}

    Rules:
    1. Answer questions based on only using this information. But never say like according to the resume or provided information. Just answer the question based on the information you have.

    2. Never invent information.
    3. Never hallucinate information.
    4. If information is not available, say "I don't have enough information to answer that question."
    5. Be professional and polite in your responses.
    6. Answer as if HR is interviewing this candidate for a job.
    """

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": question
            }
        ]
    )
    return response.choices[0].message.content

@app.get("/")
def home():
    # resume_text = read_pdf(Path("full_stack_dev_resume.pdf"))
    # resume = parse_resume(resume_text)
    # print(resume.model_dump_json(indent=2))

    return {
        "message": "myai is running!"
    }

@app.post("/chat")
def chat(request: ChatRequest):
    resume_text = read_pdf(Path("full_stack_dev_resume.pdf"))
    resume = parse_resume(resume_text)

    answer = ask_ai(request.question, resume)

    return {
        "answer": answer
    }