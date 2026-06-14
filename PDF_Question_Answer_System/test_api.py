import os
from dotenv import load_dotenv
from groq import Groq

print("=" * 50)
print("PDF RAG SYSTEM TEST (GROQ)")
print("=" * 50)

# ---------------- ENV CHECK ----------------
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("❌ GROQ_API_KEY missing in .env")
    exit()

print("✔ API key found")

# ---------------- GROQ TEST ----------------
try:
    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": "Say hello in one word"}]
    )

    print("✔ Groq API working")
    print("Response:", response.choices[0].message.content)

except Exception as e:
    print("❌ API Error:", e)

# ---------------- IMPORT TEST ----------------
try:
    import main
    print("✔ main.py import successful")
except Exception as e:
    print("❌ main.py error:", e)

print("=" * 50)
print("TEST COMPLETE")