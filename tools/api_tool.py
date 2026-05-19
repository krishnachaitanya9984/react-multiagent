from langchain_core.tools import tool
import httpx
import json

# Common fields worth extracting from popular APIs
GITHUB_REPO_FIELDS = [
    "name", "full_name", "description", "stargazers_count",
    "forks_count", "open_issues_count", "language",
    "created_at", "updated_at", "html_url", "topics"
]

@tool
def call_rest_api(url: str, method: str = "GET", params: str = "", headers: str = "") -> str:
    """
    Call any public REST API.
    - url: full endpoint URL
    - method: GET or POST
    - params: JSON string of query params or POST body
    - headers: JSON string of headers
    """
    try:
        parsed_params  = json.loads(params)  if params  else {}
        parsed_headers = json.loads(headers) if headers else {}

        with httpx.Client(timeout=10) as client:
            if method.upper() == "GET":
                response = client.get(url, params=parsed_params, headers=parsed_headers)
            elif method.upper() == "POST":
                response = client.post(url, json=parsed_params, headers=parsed_headers)
            else:
                return f"Unsupported method: {method}"

        # Try to parse as JSON and extract cleanly
        try:
            data = response.json()

            # GitHub repo endpoint — extract key fields explicitly
            if "github.com/repos" in url and isinstance(data, dict):
                extracted = {k: data[k] for k in GITHUB_REPO_FIELDS if k in data}
                return (
                    f"Status: {response.status_code}\n"
                    f"GitHub Repository Data:\n"
                    f"  Name:        {extracted.get('full_name', 'N/A')}\n"
                    f"  Description: {extracted.get('description', 'N/A')}\n"
                    f"  Stars:       {extracted.get('stargazers_count', 'N/A')}\n"
                    f"  Forks:       {extracted.get('forks_count', 'N/A')}\n"
                    f"  Language:    {extracted.get('language', 'N/A')}\n"
                    f"  Issues:      {extracted.get('open_issues_count', 'N/A')}\n"
                    f"  URL:         {extracted.get('html_url', 'N/A')}\n"
                    f"  Topics:      {', '.join(extracted.get('topics', []))}\n"
                )

            # Generic JSON — return pretty printed but capped at 2000 chars
            pretty = json.dumps(data, indent=2)
            if len(pretty) > 2000:
                # For large responses, extract top-level keys + values only
                if isinstance(data, dict):
                    summary = {k: v for k, v in data.items()
                               if not isinstance(v, (dict, list))}
                    pretty  = f"[Summarized — full response had {len(data)} fields]\n"
                    pretty += json.dumps(summary, indent=2)
                else:
                    pretty = pretty[:2000] + "\n... [truncated]"

            return f"Status: {response.status_code}\nResponse:\n{pretty}"

        except json.JSONDecodeError:
            # Not JSON — return raw text capped at 1500 chars
            return f"Status: {response.status_code}\nResponse:\n{response.text[:1500]}"

    except Exception as e:
        return f"API call failed: {str(e)}"