import streamlit as st
from mother_agent import create_agent, chat_with_qwen3

st.set_page_config(
    page_title="Mother Agent Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🤖 Mother Agent Dashboard")
st.subheader("drsaeeidi agent")

st.sidebar.header("Menu")
option = st.sidebar.selectbox(
    "Select Section",
    ("Home", "Create Agent", "Chat with Qwen3", "Manage Agents", "Reports", "Settings")
)

if option == "Home":
    st.write("### Welcome to Mother Agent Dashboard")
    st.write("- Active Agents: 5")
    st.write("- Last Agent Created: Insurance Agent")
    st.write("- Status: All services are active.")

elif option == "Create Agent":
    st.write("### Create New Agent")
    agent_name = st.text_input("Agent Name:")
    agent_domain = st.selectbox("Domain:", ["Insurance", "Marketing", "Finance", "Content"])
    agent_desc = st.text_area("Description:")
    if st.button("Create Agent"):
        if agent_name and agent_domain and agent_desc:
            create_agent(agent_name, agent_domain, agent_desc)
            st.success(f"Agent '{agent_name}' created successfully!")
        else:
            st.error("Please fill all fields.")

elif option == "Chat with Qwen3":
    st.write("### Chat with Qwen3")
    user_input = st.text_input("Message to Qwen3:")
    if st.button("Send"):
        if user_input:
            with st.spinner("Thinking..."):
                try:
                    response = chat_with_qwen3(user_input)
                    st.write("Response:", response)
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.error("Please enter a message.")

elif option == "Manage Agents":
    st.write("### Manage Child Agents")
    st.write("List of agents will appear here.")

elif option == "Reports":
    st.write("### Activity Reports")
    st.write("Charts and analytics will appear here.")

elif option == "Settings":
    st.write("### Settings")
    st.write("Model, database, and other settings.")

