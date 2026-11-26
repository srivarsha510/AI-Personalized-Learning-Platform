import os
from dotenv import load_dotenv
from openai import OpenAI

# Load API credentials
load_dotenv()

api_key = os.getenv("OPENROUTER_API_KEY")
model = os.getenv("OPENROUTER_MODEL")

if not api_key or not model:
    print("ERROR: API key or model ID is missing in .env")
    exit()

# Connect to OpenRouter
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key
)

try:
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": "Hello! Explain personalized learning in two sentences."
            }
        ]
    )

    print("\nSUCCESS! OpenRouter is connected.")
    print("\nAI Response:")
    print(response.choices[0].message.content)

except Exception as e:
    print("\nConnection failed:")
    print(e)