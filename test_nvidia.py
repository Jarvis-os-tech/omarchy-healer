import os
os.environ["NVIDIA_NIM_API_KEY"] = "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"
os.environ["NVIDIA_BASE_URL"] = "https://integrate.api.nvidia.com/v1"

from langchain_openai import ChatOpenAI

# Try different model names
models = [
    "nvidia/nemotron-3-super-120b-a12b",
    "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/llama-3.1-nemotron-70b-instruct",
    "meta/llama-3.1-405b-instruct",
    "meta/llama-3.1-70b-instruct",
]

for model in models:
    print(f"\n=== Trying {model} ===")
    try:
        llm = ChatOpenAI(
            model=model,
            base_url="https://integrate.api.nvidia.com/v1",
            api_key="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",
            temperature=0,
            max_tokens=10,
        )
        resp = llm.invoke("Say hello")
        print(f"SUCCESS: {resp.content}")
    except Exception as e:
        print(f"FAILED: {e}")
