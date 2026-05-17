from dotenv import load_dotenv
import os

load_dotenv()

# Test 1: Anthropic
from langchain_anthropic import ChatAnthropic
llm = ChatAnthropic(model="claude-haiku-4-5-20251001")
response = llm.invoke("Say hello in one word")
print("✅ Anthropic:", response.content)

# Test 2: Tavily
from tavily import TavilyClient
tavily = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
result = tavily.search("latest AI news", max_results=1)
print("✅ Tavily:", result['results'][0]['title'])

# Test 3: LangSmith
from langsmith import Client
ls_client = Client()
print("✅ LangSmith connected, project:", os.getenv("LANGCHAIN_PROJECT"))