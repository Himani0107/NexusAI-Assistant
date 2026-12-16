import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

load_dotenv()


class GeminiClient:
    def __init__(self, model_name="gemini-2.5-flash"):
        # Valid production Gemini models (ignores outdated model_name arguments from app.py)
        self.models_to_try = [
            "gemini-2.5-flash",
            "gemini-2.5-flash-lite",
        ]
        self.api_key = os.getenv("GEMINI_API_KEY")
        self.client = (
            genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=10000),  # 10s fail-fast
            )
            if self.api_key
            else None
        )

        # Backup provider (Groq) to prevent dropping to Tier 3 on Gemini 503/429 spikes
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.groq_client = Groq(api_key=self.groq_api_key) if self.groq_api_key else None
        self.groq_models = [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
        ]

    def generate(self, user_query: str, history: list, rag_chunks: list = None):
        if not self.client and not self.groq_client:
            raise RuntimeError("Neither GEMINI_API_KEY nor GROQ_API_KEY is configured.")

        system_instruction = (
            "You are a fast, concise AI assistant. Give direct, structured answers. "
            "If document excerpts are provided, answer strictly from them and cite page numbers."
        )

        # Keep last 4 turns (2 user + 2 assistant) to minimize input token latency
        formatted_history = ""
        for turn in history[-4:]:
            role = "User" if turn["role"] == "user" else "Assistant"
            formatted_history += f"{role}: {turn['content'][:400]}\n"

        rag_context = ""
        if rag_chunks:
            snippets = [f"[Page {c['page']}] {c['text']}" for c in rag_chunks]
            rag_context = "\nDocument Excerpts:\n" + "\n---\n".join(snippets) + "\n"

        full_prompt = (
            f"{rag_context}"
            f"History:\n{formatted_history}"
            f"Question: {user_query}"
        )

        last_err = None

        # 1. Primary: Google Gemini
        if self.client:
            for model in self.models_to_try:
                try:
                    response = self.client.models.generate_content(
                        model=model,
                        contents=full_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_instruction,
                            temperature=0.3,
                            max_output_tokens=1500,
                        ),
                    )
                    if response.text:
                        return response.text
                except Exception as e:
                    print(f"[Tier 2 Gemini {model} skipped]: {e}")
                    last_err = e

        # 2. Backup: Groq LPU (Sub-second failover before Tier 3)
        if self.groq_client:
            for g_model in self.groq_models:
                try:
                    chat_completion = self.groq_client.chat.completions.create(
                        messages=[
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": full_prompt},
                        ],
                        model=g_model,
                        temperature=0.3,
                        max_tokens=1500,
                        timeout=8.0,
                    )
                    reply = chat_completion.choices[0].message.content
                    if reply:
                        return reply
                except Exception as e:
                    print(f"[Tier 2 Groq {g_model} skipped]: {e}")
                    last_err = e

        # 3. Only allow app.py to drop to Tier 3 if both Gemini and Groq fail
        raise last_err or RuntimeError("All Tier 2 LLM providers failed.")

