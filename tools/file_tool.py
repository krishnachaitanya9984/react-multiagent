from langchain_core.tools import tool
import os
import json
from datetime import datetime

FILES_DIR = "agent_files"
os.makedirs(FILES_DIR, exist_ok=True)

@tool
def write_file(filename: str, content: str) -> str:
    """Write content to a file. Use this to save reports, notes, or any data."""
    filepath = os.path.join(FILES_DIR, filename)
    with open(filepath, "w", encoding='utf-8') as f:   # ← added
        f.write(content)
    return f"File written: {filepath}"

@tool
def read_file(filename: str) -> str:
    """Read content from a file. Use this to retrieve previously saved data."""
    filepath = os.path.join(FILES_DIR, filename)
    if not os.path.exists(filepath):
        return f"File not found: {filepath}"
    with open(filepath, "r", encoding='utf-8') as f:   # ← added
        return f.read()

@tool
def list_files() -> str:
    """List all available files the agent has saved."""
    files = os.listdir(FILES_DIR)
    if not files:
        return "No files found."
    return "\n".join(files)

@tool
def append_to_file(filename: str, content: str) -> str:
    """Append new content to an existing file (e.g. adding log entries)."""
    filepath = os.path.join(FILES_DIR, filename)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with open(filepath, "a", encoding='utf-8') as f:   # ← added
        f.write(f"\n[{timestamp}] {content}")
    return f"Appended to: {filepath}"