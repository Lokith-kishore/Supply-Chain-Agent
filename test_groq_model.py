"""Quick test to inspect raw Groq response structure for the new models."""
import sys, os
sys.path.insert(0, ".")
from dotenv import load_dotenv
load_dotenv()

from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

for model in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
    print(f"\nTesting model: {model}")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello in one sentence."}],
            max_tokens=128,
            temperature=0.2,
        )
        c = resp.choices[0]
        print(f"  finish_reason : {c.finish_reason}")
        print(f"  content       : {repr(c.message.content)[:200]}")
        # Check for reasoning/thinking fields
        msg = c.message
        for attr in ["reasoning_content", "tool_calls", "function_call", "refusal"]:
            val = getattr(msg, attr, "N/A")
            if val and val != "N/A":
                print(f"  {attr}: {repr(str(val))[:100]}")
        print(f"  usage: {resp.usage}")
    except Exception as e:
        print(f"  ERROR: {e}")
