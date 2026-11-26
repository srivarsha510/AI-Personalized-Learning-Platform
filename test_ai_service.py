
from ai_service import generate_ai_response

try:
    answer = generate_ai_response(
        prompt="What is personalized learning? Explain in two sentences.",
        system_prompt="You are a helpful AI tutor for students."
    )

    print("\nSUCCESS! AI Service is working.")
    print("\nAI Tutor Response:")
    print(answer)

except Exception as e:
    print("\nAI Service Error:")
    print(e)
