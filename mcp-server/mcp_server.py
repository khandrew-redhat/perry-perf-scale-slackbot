# mcp-server/mcp_server.py

from fastapi import FastAPI
from pydantic import BaseModel
import requests
from bs4 import BeautifulSoup

app = FastAPI()

class URLRequest(BaseModel):
    url: str

@app.post("/extract")
def extract_content(data: URLRequest):
    html = requests.get(data.url).text
    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(separator="\n", strip=True)
    return [{"content": text, "source": data.url}]
