import os
os.environ["NVIDIA_NIM_API_KEY"] = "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"
os.environ["NVIDIA_BASE_URL"] = "https://integrate.api.nvidia.com/v1"

from openai import OpenAI

client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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",
)

# Test with different models
models = [
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3-super-120b-a12b",
]

for model in models:
    print(f"\n=== Trying {model} ===")
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say hello in JSON format: {\"greeting\": \"hello\"}"}],
            temperature=0,
            max_tokens=50,
        )
        print(f"SUCCESS: {resp.choices[0].message.content}")
    except Exception as e:
        print(f"FAILED: {e}")
