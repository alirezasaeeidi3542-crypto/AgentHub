# dr_saeeidi_tools.py

import os
import asyncio
import subprocess
from typing import Optional, Dict, Any, Tuple
import httpx

# ========================
# Tool Base Class
# ========================
class BaseTool:
    name: str

    async def execute(self, **kwargs) -> Any:
        raise NotImplementedError

    def validate_parameters(self, **kwargs) -> Tuple[bool, Optional[str]]:
        return True, None

# ========================
# Calculator Tool
# ========================
class CalculatorTool(BaseTool):
    name = "calculator"

    async def execute(self, expression: str) -> Dict[str, Any]:
        try:
            result = eval(expression)
            return {"result": result}
        except Exception as e:
            return {"error": str(e)}

# ========================
# File Operations Tool
# ========================
class FileOperationsTool(BaseTool):
    name = "file_ops"

    def _sanitize_path(self, path: str) -> Optional[str]:
        # جلوگیری از مسیرهای خارج از پوشه فعلی
        if ".." in path or os.path.isabs(path):
            return None
        return os.path.join(os.getcwd(), path)

    async def read_file(self, path: str) -> Dict[str, Any]:
        safe_path = self._sanitize_path(path)
        if not safe_path or not os.path.exists(safe_path):
            return {"error": "Invalid file path"}
        with open(safe_path, "r", encoding="utf-8") as f:
            content = f.read()
        return {"content": content}

    async def write_file(self, path: str, content: str) -> Dict[str, Any]:
        safe_path = self._sanitize_path(path)
        if not safe_path:
            return {"error": "Invalid file path"}
        with open(safe_path, "w", encoding="utf-8") as f:
            f.write(content)
        return {"status": "success"}

# ========================
# Web Search Tool
# ========================
class WebSearchTool(BaseTool):
    name = "web_search"

    async def execute(self, query: str) -> Dict[str, Any]:
        search_url = f"https://www.google.com/search?q={query}"
        async with httpx.AsyncClient(timeout=10) as client:
            response = await client.get(search_url)
        return {"url": search_url, "status": response.status_code, "content_snippet": response.text[:500]}

# ========================
# Web Scraper Tool
# ========================
class WebScraperTool(BaseTool):
    name = "web_scraper"

    async def execute(self, url: str) -> Dict[str, Any]:
        async with httpx.AsyncClient(timeout=10) as client:
            try:
                response = await client.get(url)
                return {"status": response.status_code, "content_snippet": response.text[:500]}
            except Exception as e:
                return {"error": str(e)}

# ========================
# Code Executor Tool
# ========================
class CodeExecutorTool(BaseTool):
    name = "code_executor"

    async def execute(self, code: str, language: str = "python") -> Dict[str, Any]:
        if language == "python":
            try:
                local_vars = {}
                exec(code, {}, local_vars)
                return {"result": local_vars}
            except Exception as e:
                return {"error": str(e)}
        else:
            # اجرای کد با Node.js یا bash
            cmd = []
            if language == "node":
                cmd = ["node", "-e", code]
            elif language == "bash":
                cmd = ["bash", "-c", code]
            else:
                return {"error": "Unsupported language"}
            try:
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await process.communicate()
                return {"stdout": stdout.decode(), "stderr": stderr.decode()}
            except Exception as e:
                return {"error": str(e)}

# ========================
# Tool Manager
# ========================
class ToolManager:
    def __init__(self):
        self.tools = {}

    def register(self, tool: BaseTool):
        self.tools[tool.name] = tool

    async def execute(self, tool_name: str, **kwargs):
        tool = self.tools.get(tool_name)
        if not tool:
            return {"error": f"Tool {tool_name} not found"}
        is_valid, err = tool.validate_parameters(**kwargs)
        if not is_valid:
            return {"error": err}
        return await tool.execute(**kwargs)

# ========================
# Example Usage
# ========================
async def example_usage():
    manager = ToolManager()
    manager.register(CalculatorTool())
    manager.register(FileOperationsTool())
    manager.register(WebSearchTool())
    manager.register(WebScraperTool())
    manager.register(CodeExecutorTool())

    # Calculator
    calc_result = await manager.execute("calculator", expression="2 + 3 * 5")
    print("Calculator Result:", calc_result)

    # File Write
    write_result = await manager.execute("file_ops", path="test.txt", content="Hello Dr.Saeeidi!")
    print("Write File Result:", write_result)

    # File Read
    read_result = await manager.execute("file_ops", path="test.txt")
    print("Read File Result:", read_result)

    # Web Search
    search_result = await manager.execute("web_search", query="OpenAI")
    print("Web Search Result:", search_result)

    # Web Scraper
    scrape_result = await manager.execute("web_scraper", url="https://example.com")
    print("Web Scraper Result:", scrape_result)

    # Python Code Execution
    code_result = await manager.execute("code_executor", code="x=5\ny=10\nz=x+y")
    print("Python Code Execution Result:", code_result)

# ========================
# Run Example
# ========================
if __name__ == "__main__":
    asyncio.run(example_usage())
