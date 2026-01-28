import os
import streamlit as st
from groq import Groq

# 1. Page Configuration
st.set_page_config(page_title="Llama Heuristic AI", page_icon="🦙")

# 2. Secure API Key Setup
# We use your provided key directly
os.environ["GROQ_API_KEY"] = "*****************"
api_key = os.environ.get("GROQ_API_KEY")

# 3. Model Configuration for 2026
CURRENT_MODEL = "llama-3.3-70b-versatile"

# Initialize the Groq client
@st.cache_resource
def get_groq_client():
    return Groq(api_key=api_key)

client = get_groq_client()

def simple_heuristic(user_input):
    """
    Decision-making layer: Returns 'APPROVED' or 'REJECTED'.
    Heuristic: Input must be at least 10 characters long.
    """
    if len(user_input.strip()) >= 10:
        return "APPROVED"
    return "REJECTED"

def forward_to_llama(text):
    """
    Sends approved text to llama-3.3-70b-versatile via Groq.
    """
    try:
        completion = client.chat.completions.create(
            model=CURRENT_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": text}
            ],
            temperature=0.7,
            max_tokens=1024
        )
        return completion.choices[0].message.content
    except Exception as e:
        return f"API Error: {str(e)}"

# 4. Streamlit UI
st.title("🦙 Llama-3.3 Decision Layer")
st.sidebar.title("AI Settings")
st.sidebar.info(f"Model: {CURRENT_MODEL}")

st.write("Enter a prompt. The **Heuristic Layer** must approve it before it reaches the AI.")

user_query = st.text_area("Your Message:", placeholder="Type at least 10 characters...")

if st.button("Process Request"):
    if not user_query:
        st.warning("Please enter some text.")
    else:
        # Step 1: Check the Heuristic
        status = simple_heuristic(user_query)
        
        st.write(f"**Heuristic Decision:** `{status}`")
        
        if status == "APPROVED":
            with st.spinner("Heuristic passed. Fetching AI response..."):
                # Step 2: Forward to Llama
                response = forward_to_llama(user_query)
                st.subheader("AI Response:")
                st.success(response)
        else:
            st.error("REJECTED: Your input is too short. The heuristic layer requires at least 10 characters.")

st.markdown("---")
st.caption("Powered by Groq LPU & Llama-3.3-70b-versatile")
