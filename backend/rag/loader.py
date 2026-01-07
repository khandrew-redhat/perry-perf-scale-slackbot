# backend/rag/loader.py

import requests
from langchain_core.documents import Document
from urllib.parse import urlparse
import re
import time

def load_from_mcp(urls):
    """
    Load documents from URLs using the MCP server.
    Returns empty list if MCP server is not available.
    """
    documents = []

    for url in urls:
        try:
            response = requests.post("http://localhost:5000/extract", json={"url": url}, timeout=10)
            response.raise_for_status()
            data = response.json()
            for item in data:
                documents.append(Document(page_content=item["content"], metadata={"source": item["source"]}))
        except requests.exceptions.ConnectionError:
            print(f"Warning: MCP server not available at http://localhost:5000. Skipping web URL: {url}")
            break  # Skip remaining URLs if server is down
        except requests.exceptions.RequestException as e:
            print(f"Warning: Error loading URL {url}: {e}")
            continue  # Continue with other URLs
    
    return documents

def load_from_confluence(confluence_url, token):
    """
    Load documents from Confluence page and all its subpages.
    
    Args:
        confluence_url: Full Confluence URL (e.g., https://spaces.redhat.com/spaces/PerfScale/pages/103427457/PerfScaleEng+Home)
        token: Personal Access Token for authentication
    
    Returns:
        List of Document objects
    """
    documents = []
    
    # Extract page ID from URL
    # URL format: https://spaces.redhat.com/spaces/{space}/pages/{page_id}/{title}
    match = re.search(r'/pages/(\d+)/', confluence_url)
    if not match:
        raise ValueError(f"Could not extract page ID from URL: {confluence_url}")
    
    page_id = match.group(1)
    
    # Extract base URL (Confluence instance)
    parsed = urlparse(confluence_url)
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    
    # Set up authentication headers
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json"
    }
    
    # Track visited pages to avoid duplicates
    visited_pages = set()
    
    def make_request_with_retry(url, params=None, max_retries=5):
        """Make a request with exponential backoff retry for rate limiting."""
        for attempt in range(max_retries):
            try:
                response = requests.get(url, headers=headers, params=params)
                
                # If we get a 429, wait and retry
                if response.status_code == 429:
                    # Get retry-after header if available, otherwise use exponential backoff
                    retry_after = response.headers.get('Retry-After')
                    if retry_after:
                        wait_time = int(retry_after)
                    else:
                        # Exponential backoff: 2^attempt seconds, max 60 seconds
                        wait_time = min(2 ** attempt, 60)
                    
                    print(f"Rate limited (429). Waiting {wait_time} seconds before retry {attempt + 1}/{max_retries}...")
                    time.sleep(wait_time)
                    continue
                
                response.raise_for_status()
                return response
                
            except requests.exceptions.RequestException as e:
                if attempt == max_retries - 1:
                    raise
                # For other errors, wait a bit and retry
                wait_time = min(2 ** attempt, 10)
                print(f"Request error: {e}. Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
        
        raise requests.exceptions.RequestException(f"Failed after {max_retries} retries")
    
    def fetch_page_and_children(page_id):
        """Recursively fetch a page and all its child pages."""
        if page_id in visited_pages:
            return
        
        visited_pages.add(page_id)
        
        try:
            # Fetch page content with body and children
            page_url = f"{base_url}/rest/api/content/{page_id}"
            params = {
                "expand": "body.storage,children.page,space,version"
            }
            
            # Add delay between requests to avoid rate limiting
            time.sleep(0.2)  # 200ms delay between requests
            
            response = make_request_with_retry(page_url, params=params)
            page_data = response.json()
            
            # Extract page content
            title = page_data.get("title", "Untitled")
            print(f"  ✓ Fetched: {title} (ID: {page_id})")
            body_storage = page_data.get("body", {}).get("storage", {}).get("value", "")
            
            # Get page URL for metadata
            page_web_url = f"{base_url}{page_data.get('_links', {}).get('webui', '')}"
            if not page_web_url.startswith("http"):
                # Fallback: construct URL from space and page info
                space_key = page_data.get("space", {}).get("key", "")
                page_web_url = f"{base_url}/spaces/{space_key}/pages/{page_id}/{title.replace(' ', '+')}"
            
            # Parse HTML content to plain text (basic extraction)
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(body_storage, "html.parser")
            text_content = soup.get_text(separator="\n", strip=True)
            
            # Only add document if it has content
            if text_content.strip():
                documents.append(Document(
                    page_content=f"Title: {title}\n\n{text_content}",
                    metadata={
                        "source": page_web_url,
                        "title": title,
                        "page_id": page_id
                    }
                ))
            
            # Recursively fetch child pages (handle pagination)
            children_data = page_data.get("children", {}).get("page", {})
            children = children_data.get("results", [])
            
            # Handle pagination if there are more results
            while True:
                for child in children:
                    child_id = child.get("id")
                    if child_id:
                        fetch_page_and_children(child_id)
                
                # Check if there are more pages
                links = children_data.get("_links", {})
                next_link = links.get("next")
                if not next_link:
                    break
                
                # Fetch next page of children
                next_url = f"{base_url}{next_link}"
                time.sleep(0.5)  # Delay between pagination requests
                next_response = make_request_with_retry(next_url)
                children_data = next_response.json()
                children = children_data.get("results", [])
                    
        except requests.exceptions.RequestException as e:
            print(f"Error fetching page {page_id} after retries: {e}")
            # Continue processing other pages even if one fails
    
    # Start fetching from the root page
    fetch_page_and_children(page_id)
    
    return documents
