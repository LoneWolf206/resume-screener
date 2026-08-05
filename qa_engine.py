import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def answer_resume_question(question, resume_text):
    prompt = f"""You are a recruiting assistant. Answer the question based only on the resume content provided below.
If the answer is not in the resume, say "This information is not present in the resume."

Resume:
{resume_text}

Question: {question}

Answer:"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.3
    )

    return response.choices[0].message.content