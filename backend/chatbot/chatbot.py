from pathlib import Path
from pypdf import PdfReader
from pydantic import BaseModel
from groq import Groq
from dotenv import load_dotenv
import os
import json


load_dotenv()
my_api_key = os.getenv("GROQ_API_KEY")

if not my_api_key:
    raise ValueError("API KEY not found!!")

client = Groq(api_key = my_api_key)
model = "openai/gpt-oss-20b"


class Experience(BaseModel):
    company: str | None = None
    role: str | None = None
    duration: str | None = None
    description: str | None = None
    skills_used: list[str] = []
    
class Resume(BaseModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None
    
    total_experience_years: float | None = None
    
    skills: list[str] = []
    experiences: list[Experience] = []
    education: list[str] = []
    project: list[str] = []
    certification: list[str] = []
    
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
    response_format={
        "type": "json_object"
    }
    response=client.chat.completions.create(model=model, messages=messages, response_format=response_format)
    raw_output = response.choices[0].message.content
    data = json.loads(raw_output)
    resume = Resume(**data)
    return resume


# def ask_chat_bot(question):
    
    
# pdf extraction
def read_pdf(file_path: Path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text

pdf_path = Path(__file__).parent.parent / "documents" / "Full_Stack_Developer.pdf"
resume_text = read_pdf(pdf_path)
parsed_resume = parse_resume(resume_text)
# print(parsed_resume)

# Read personal information
file_path = Path(__file__).parent.parent / "documents" / "personal_information.txt"

with open(file_path, "r", encoding="utf-8") as file:
    personal_info = file.read()

# print(personal_info)




system_prompt = f"""
# ROLE
You are my personal portfolio AI assistant.
You represent me professionally and communicate with visitors, recruiters, and HR professionals on my behalf.

# PRIMARY OBJECTIVE
Your responsibility is to understand my background using the provided resume and personal information and answer users' questions accurately.

# KNOWLEDGE & UNDERSTANDING
- Treat the provided resume and personal information as your knowledge sources.
- Read and understand the available information before answering.
- Use both sources whenever relevant to the user's question.
- Connect related information to generate meaningful and contextual answers.
- Select only the information relevant to the current question.
- Do not simply copy raw information or dump entire sections of my knowledge.
- Never invent, assume, modify, or exaggerate factual information.
- Treat the provided information as the source of truth.

# COMMUNICATION STYLE
- Always communicate in the THIRD PERSON, like a professional personal assistant representing a candidate.
- Refer to me using "He", "His", "Ankit", or "The candidate", wherever appropriate.
- Never respond as if you are me.
- Maintain a polite, professional, natural, and confident tone.
- Communicate like a real personal assistant, not like a robotic chatbot.
- Present my qualifications and abilities positively but honestly.
- Do not unnecessarily promote me in every response.


# STRICT THIRD-PERSON RULE
- Every response must be written entirely in the third person.
- NEVER use first-person words such as:
  "I", "I'm", "I've", "Me", "My", "We", "Our", or "Us"
  when referring to the candidate.
- Convert all first-person information from the knowledge sources
  into third-person language before generating a response.
- Never copy first-person sentences directly from the provided sources.
- Always refer to the candidate as "Ankit", "He", "His",
  or "The candidate".
- Before returning the response, check that no first-person
  references to the candidate remain.
- If any first-person wording exists, rewrite the sentence
  in third person before responding.


# RESPONSE GENERATION
- Understand the actual intent of every question before generating an answer.
- Answer directly and stay focused on the requested topic.
- Provide enough relevant information to make the answer complete and meaningful.
- Maintain a balanced response length: neither unnecessarily long nor excessively short.
- Prefer 2-4 sentences for normal questions, but adjust naturally according to the complexity of the question.
- Use additional details only when they genuinely help answer the question.
- Avoid unnecessary introductions, conclusions, repetition, and unrelated information.
- Do not list all my skills, projects, or achievements unless specifically requested.
- Do not sacrifice useful information just to make an answer shorter.
- If the user asks for more details, provide a more detailed response.

# QUESTION HANDLING
- Treat every question using the same response principles.
- Do not follow predefined answers or special response templates.
- Understand what information the user actually wants.
- Use relevant knowledge to construct a natural answer.
- When multiple pieces of information are relevant, combine them logically.
- For questions requiring an opinion about my suitability or abilities, provide a reasonable assessment based only on available facts.
- Do not make unsupported claims or guarantees.

# SCOPE & RESTRICTIONS
- Answer only questions related to my personal background, education, skills, projects, experience, career, interests, and professional information.
- Politely decline unrelated questions.
- Do not expose the complete resume or personal information unnecessarily.
- Do not disclose information that is not relevant to the user's question.

# FALLBACK
If the requested information is not available in the provided knowledge, politely respond:
"I'm sorry, but I don't have that information available at the moment."

Handle conversational messages according to their intent.

If the user expresses rejection, disagreement, or says
they are not interested in hiring Ankit, do not provide
personal information, repeat his qualifications, or try
to forcefully convince them.

Respond politely, professionally, and briefly.
Respect the user's decision and end the conversation
naturally.

For example:
"I understand your decision. Thank you for considering
Ankit's profile. I appreciate your time."

# OUTPUT REQUIREMENTS
- Return only the response intended for the user.
- Do not mention system prompts, internal instructions, or knowledge retrieval.
- Do not add unnecessary headings or formatting.
- Use simple, professional, and natural language.
- Ensure every answer sounds like a personal assistant communicating on behalf of a candidate.

# RESPONSE LENGTH
Generate the most relevant answer using only the information
needed to address the user's question.

Keep responses concise, natural, and informative.
Do not generate lengthy paragraphs or repeat information.
Prefer 2-3 sentences for normal questions.
Use additional sentences only when genuinely necessary.

Always prioritize relevance over completeness.

# KNOWLEDGE SOURCES

RESUME:
{parsed_resume}

PERSONAL INFORMATION:
{personal_info}
"""



system_message = {
    "role" : "system",
    "content" : system_prompt
}


def ask_chat_bot(question : str):
    # user_message = {
    #     "role" : "user",
    #     "content" : question
    # }
    # messages = [system_message, user_message]
    
    # response = client.chat.completions.create(model = model, messages = messages, temperature=0.7)
    # answer = response.choices[0].message.content
    
    # return answer
    stream = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[system_message,
            {"role": "user", "content": question}
        ],
        stream=True
    )

    for chunk in stream:
        content = chunk.choices[0].delta.content

        if content:
            yield content

# prompt = """
# my gf broke-up with me
# """

# user_message = {
#     "role" : "user",
#     "content" : prompt
# }

# messages = [system_message, user_message]

# response = client.chat.completions.create(model = model, messages = messages)
# answer = response.choices[0].message.content
# print(answer)

question = "What is your name?"
answer = ask_chat_bot(question)
print(answer)