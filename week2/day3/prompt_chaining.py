import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
import time

load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("GROQ_API_KEY environment variable is not set.")

client = Groq(api_key=my_api_key)
model="openai/gpt-oss-120b"

JD="""
We are hiring a Backend Python Developer.

Requirements:
- Strong Python programming skills
- FastAPI or django experience
- PostgreSQL or MySQL experience
- Docker
- AWS
- REST APIs
- 2+ years of experience in backend development
"""

RESUME="""
Name: Rahul Sharma

Experience:
3 years as a Software Backend Developer.

Skills:
Python, FastAPI, MySQL, Docker,
REST APIs, Git

Projects:
Built a food delivery backend using
FastAPI and MySQL.

Deployed applications using Docker.
"""

def ask_llm(system_prompt, user_prompt):
    system_message={
        "role": "system",
        "content": system_prompt
    }

    user_message={
        "role": "user",
        "content": user_prompt
    }

    messages=[system_message, user_message]
    response = client.chat.completions.create(model=model, messages=messages)
    answer=response.choices[0].message.content
    return answer

def step1_resume_extraction(RESUME):
    # extract skills from resume
    system_prompt="""
    You are a professional HR assistant. You will be given a resume and you need to extract the skills from it.
    Only return the skills no other information. Do not return any other information. Do not invent any skills that are not present in the resume by yourself.
    Output format:
    Output the skills and experience in a comma separated format.
    """

    user_prompt=f"""
    Extract the skills from the following resume:
    {RESUME}
    """

    return ask_llm(system_prompt, user_prompt)


def step2_JD_extraction(JD):
    # extract skills from JD
    system_prompt="""
    You are a professional HR assistant. You will be given a job description and you need to extract the required skills from it.
    Only return the skills no other information. Do not return any other information. Do not invent any skills that are not present in the job description by yourself.
    Output format:
    Output the skills and experience in a comma separated format.
    """

    user_prompt=f"""
    Extract the skills from the following job description:
    {JD}
    """

    return ask_llm(system_prompt, user_prompt)

def step3_match_skills(candidate, jd):
    system_prompt="""
    You are a professional HR assistant. compare the skills of candidate and the job description and return a list of skills that are present in both the candidate's resume and the job description. Only return the skills no other information. Do not return any other information. Do not invent any skills that are not present in the candidate's resume or the job description by yourself.

    Output format:
    1. Produce a final score on the basis of the skills match between 1 and 100.
    2. Produce a short verdict whether the candidate is a good fit for the job or not based on the skills match.
    """

    user_prompt=f"""
    Compare and match the skills
    JD: {jd}
    Candidate: {candidate}
    and give me detailed analysis whether the candidate is a good fit for the job or not based on the skills match. And where the student lacks
    """

    return ask_llm(system_prompt, user_prompt)

candidate_skills=step1_resume_extraction(RESUME)
time.sleep(2)
jd_skills=step2_JD_extraction(JD)
time.sleep(2)
score=step3_match_skills(candidate_skills, jd_skills)
print("Final score is: ", score)
