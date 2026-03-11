"""
Response Generation Module
Handles AI-powered answer generation using Google Gemini.
"""

import os
import textwrap
from pathlib import Path
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage


def generate_answer(query, retrieved_docs, chat_history=None):
    """
    Generate an AI-powered answer using Google Gemini 2.5 Flash Lite.
    Uses retrieved documents as context to provide accurate, Thai-language responses.
    Incorporates chat history for contextual question re-phrasing.

    Args:
        query (str): The user's question
        retrieved_docs (list): List of retrieved Document objects from vector store
        chat_history (list, optional): List of previous messages for context

    Returns:
        tuple: (answer_text, input_tokens, output_tokens) - The AI-generated answer and token usage

    Raises:
        ValueError: If API key is missing or generation fails
    """

    env_path = Path(__file__).parent / ".env"
    load_dotenv(dotenv_path=env_path)

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "❌ GOOGLE_API_KEY not found. Please ensure:\n"
            f"  1. You have a .env file at: {env_path.resolve()}\n"
            "  2. GOOGLE_API_KEY=your_key_here is set (no quotes, no spaces)\n"
            "  3. You've obtained your API key from: https://ai.google.dev/"
        )

    try:
        chat_model = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            temperature=0.3,
            google_api_key=api_key
        )
    except Exception as e:
        raise ValueError(f"❌ Failed to initialize Gemini model: {str(e)}")

    # Re-phrase query using chat history for context
    contextual_query = query
    if chat_history:
        history_text = "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history[-6:]])
        rephrase_prompt = f"""
        จากประวัติการสนทนา:
        {history_text}
        
        คำถามล่าสุดของผู้ใช้: "{query}"
        
        ถ้าคำถามอ้างอิงถึงสิ่งที่พูดคุยมาก่อนหน้านี้ ให้ re-phrase คำถามให้ชัดเจนขึ้น
        ถ้าไม่ ให้ใช้คำถามเดิม
        
        คำถามที่ re-phrase แล้ว:
        """
        
        rephrase_messages = [
            SystemMessage(content="คุณเป็นผู้ช่วย re-phrase คำถามให้ชัดเจนตามบริบท"),
            HumanMessage(content=rephrase_prompt)
        ]
        
        rephrased_response = chat_model.invoke(rephrase_messages)
        contextual_query = rephrased_response.content.strip()

    # System prompt in Thai
    system_prompt = (
        "คุณเป็นผู้ช่วยวิจัย ให้สรุปคำตอบอย่างชัดเจนและกระชับโดยใช้เฉพาะบริบทที่ให้มา "
        "ตอบเป็นภาษาไทย และหากเป็นไปได้ ให้อ้างอิงส่วนของบริบทที่ใช้ในการตอบคำถาม "
        "หากคำตอบไม่อยู่ในบริบท ให้บอกว่าคุณไม่รู้ตามเอกสารที่ให้มา"
    )

    # Combine retrieved documents into context
    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"คำถาม: {contextual_query}\n\nบริบท:\n{context}")
    ]

    # Call Gemini API with detailed error handling
    try:
        response = chat_model.invoke(messages)
        
        # Safe access to usage metadata using .get()
        usage = response.usage_metadata if hasattr(response, 'usage_metadata') else {}
        input_tokens = usage.get("input_tokens", 0) if isinstance(usage, dict) else getattr(usage, "input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0) if isinstance(usage, dict) else getattr(usage, "output_tokens", 0)
        
        return response.content, input_tokens, output_tokens

    except Exception as e:
        error_msg = str(e).lower()
        original_error = str(e)

        if "404" in error_msg or "not_found" in error_msg:
            raise ValueError(
                "❌ Model not found (404).\n"
                "  → ตรวจสอบชื่อ model ที่ใช้\n"
                f"  → Original error: {original_error}"
            )
        elif "api_key" in error_msg or "unauthorized" in error_msg or "403" in error_msg:
            raise ValueError(
                "❌ API key invalid or unauthorized.\n"
                "  → ตรวจสอบ key ที่ https://aistudio.google.com/app/apikey\n"
                f"  → Original error: {original_error}"
            )
        elif "quota" in error_msg or "rate_limit" in error_msg or "429" in error_msg:
            raise ValueError(
                "❌ API quota exceeded (429).\n"
                "  → รอสักครู่แล้วลองใหม่ หรือตรวจสอบ quota ที่ https://ai.google.dev/\n"
                f"  → Original error: {original_error}"
            )
        elif "region" in error_msg or "location" in error_msg or "unavailable" in error_msg:
            raise ValueError(
                "❌ Region not supported.\n"
                "  → Gemini API ไม่รองรับบางประเทศ ลองใช้ VPN\n"
                f"  → Original error: {original_error}"
            )
        else:
            raise ValueError(
                f"❌ Unexpected error calling Gemini API:\n"
                f"  → {original_error}\n"
                f"  → ตรวจสอบ: pip install --upgrade langchain-google-genai google-generativeai"
            )



def print_generated_answer(query, answer):
    """
    Pretty-print the AI-generated answer.

    Args:
        query (str): The original user query
        answer (str): The AI-generated answer
    """

    print("\n" + "╔" + "═" * 78 + "╗")
    print("║" + "🤖 AI-GENERATED ANSWER".center(78) + "║")
    print("╠" + "═" * 78 + "╣")
    print(f"║ Question: {query}")
    print("║" + "─" * 78 + "║")
    print("║ Answer:")
    print("║" + "─" * 78 + "║")
    for line in answer.split('\n'):
        if line.strip():
            # Wrap long lines to fit within 70 characters using textwrap
            wrapped_lines = textwrap.wrap(line, width=70)
            for wrapped_line in wrapped_lines:
                print(f"║ {wrapped_line:<76} ║")
        else:
            print("║" + " " * 78 + "║")
    print("╚" + "═" * 78 + "╝\n")