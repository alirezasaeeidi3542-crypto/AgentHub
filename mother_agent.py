import os
import requests
from dotenv import load_dotenv

load_dotenv()

def create_agent(name, domain, description):
    # Create agent logic here
    print(f"Agent {name} in domain {domain} created with description: {description}")
    # Example: Save to file or database
    with open(f"agents/{name}.txt", "w", encoding="utf-8") as f:
        f.write(f"Name: {name}\nDomain: {domain}\nDescription: {description}\nOwner: {os.getenv('OWNER_NAME')}\n")
    print(f"✅ Agent {name} saved to agents/{name}.txt")

def chat_with_qwen3(message):
    api_url = os.getenv("QWEN3_API_URL")
    model = os.getenv("LM_STUDIO_MODEL")
    
    response = requests.post(
        f"{api_url}/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": message}]
        }
    )
    response.raise_for_status()
    return response.json()['choices'][0]['message']['content']

