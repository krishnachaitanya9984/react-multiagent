from langchain_core.tools import tool
from tavily import TavilyClient
import os
from dotenv import load_dotenv

load_dotenv()

@tool
def web_search(query: str) -> str:
    """Search the web for current information on any topic."""
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    results = client.search(query, max_results=3)
    
    # Format results cleanly for the agent
    formatted = []
    for r in results['results']:
        formatted.append(f"Title: {r['title']}\nURL: {r['url']}\nSummary: {r['content'][:300]}")
    
    return "\n\n---\n\n".join(formatted)