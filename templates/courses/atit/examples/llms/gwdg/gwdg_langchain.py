# %%
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import tool

load_dotenv(override=True)
api_key = os.getenv("ACADEMICCLOUD_API_KEY")

# You can find a list of currently available models
# at https://saia.gwdg.de/models
model = init_chat_model(
    api_key=api_key,
    model_provider="openai",
    model="deepseek-v4-flash-0731",
    base_url="https://chat-ai.academiccloud.de/v1",
    temperature=1,
)


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a given city or location."""
    print(f"get_weather has been called with location: {location}.")
    return f"The current weather in {location} is 20°C and sunny."


agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

# %%
# LLM Call
result = agent.invoke(
    {"messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]}
)
print("\n----AI Response----")
print({result["messages"][-1].content})
