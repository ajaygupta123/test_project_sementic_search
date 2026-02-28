import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()


def chat(prompt: str, model: str = "gpt-4o-mini") -> str:
    """Send a prompt to OpenAI and return the response text."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content
