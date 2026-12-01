import os
os.environ["NVIDIA_NIM_API_KEY"] = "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"
os.environ["NVIDIA_BASE_URL"] = "https://integrate.api.nvidia.com/v1"

from langchain_openai import ChatOpenAI

model = "nvidia/nemotron-3-ultra-550b-a55b"
llm = ChatOpenAI(
    model=model,
    base_url="https://integrate.api.nvidia.com/v1",
    api_key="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",
    temperature=0,
    max_tokens=50,
)
resp = llm.invoke("Reply with a one sentence JSON: {\"test\": \"ok\"}")
print(f"Response: {resp.content}")
