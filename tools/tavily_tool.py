from tavily import TavilyClient

from tools.config import get_secret


# https://www.tavily.com/
# Signup and login, On dashboard -> under api keys you will see the default key.
# Use that or click on + to create new one. Then save it in .env file
# (or in Streamlit Cloud: Manage app -> Settings -> Secrets).


def tavily_search(query):
    """Search the web with Tavily and return a short, readable summary."""
    api_key = get_secret("TAVILY_API_KEY")
    if not api_key:
        return (
            "Tavily API key is missing. Set TAVILY_API_KEY in your .env file "
            "or in Streamlit app Secrets."
        )

    client = TavilyClient(api_key=api_key)

    response = client.search(
        query=query,
        max_results=5
    )

    results = []

    for i, r in enumerate(response["results"], 1):
        title   = r.get("title", "Unknown")
        url     = r.get("url", "")
        snippet = r.get("content", "").strip()
        # Keep only the first 300 characters to avoid wall-of-text
        if len(snippet) > 300:
            snippet = snippet[:300].rsplit(" ", 1)[0] + "..."

        results.append(f"{i}. **{title}**\n   {url}\n   {snippet}")

    return "\n\n".join(results)
