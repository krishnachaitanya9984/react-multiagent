from langchain_core.tools import tool
import httpx
import json

@tool
def call_rest_api(url: str, method: str = "GET", params: str = "", headers: str = "") -> str:
    """
    Call any public REST API.
    - url: full endpoint URL
    - method: GET or POST
    - params: JSON string of query params or POST body  e.g. '{"q": "python"}'
    - headers: JSON string of headers e.g. '{"Authorization": "Bearer token"}'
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
                return f"❌ Unsupported method: {method}"

        # Limit response size so agent isn't overwhelmed
        result = response.text[:1500]
        return f"Status: {response.status_code}\nResponse:\n{result}"

    except Exception as e:
        return f"❌ API call failed: {str(e)}"