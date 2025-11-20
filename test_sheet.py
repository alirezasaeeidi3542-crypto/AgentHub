def test_create_agent():
    from mother_agent import create_agent
    create_agent("Test Agent", "Marketing", "A test agent")
    print("✅ Agent created successfully")

def test_chat_with_qwen3():
    from mother_agent import chat_with_qwen3
    try:
        response = chat_with_qwen3("Hello")
        print("Response:", response)
    except Exception as e:
        print(f"❌ Error in chat: {str(e)}")

if name == "__main__":
    test_create_agent()
    test_chat_with_qwen3()

