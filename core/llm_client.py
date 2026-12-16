import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from groq import Groq

load_dotenv()


class GeminiClient:
    def __init__(self, model_name="gemini-3.8-flash"):
        # Active free-tier Gemini models
        self.models_to_try = [
            "gemini-3.8-flash",
            "gemini-3.5-flash-lite",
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

        # Active Groq LPU models
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.groq_client = Groq(api_key=self.groq_api_key) if self.groq_api_key else None
        self.groq_models = [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
        ]

        self.last_provider = "Groq + Gemini"

    def _call_groq(self, system_instruction: str, full_prompt: str):
        if not self.groq_client:
            return None, None
        last_err = None
        for g_model in self.groq_models:
            try:
                chat_completion = self.groq_client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_instruction},
                        {"role": "user", "content": full_prompt},
                    ],
                    model=g_model,
                    temperature=0.3,
                    max_tokens=2000,
                    timeout=8.0,
                )
                reply = chat_completion.choices[0].message.content
                if reply:
                    short_name = g_model.split("/")[-1]
                    self.last_provider = f"Groq ({short_name})"
                    print(f"[Tier 2 Success] Answered by Groq ({g_model})")
                    return reply, None
            except Exception as e:
                print(f"[Tier 2 Groq {g_model} skipped]: {e}")
                last_err = e
        return None, last_err

    def _call_gemini(self, system_instruction: str, full_prompt: str):
        if not self.client:
            return None, None
        last_err = None
        for model in self.models_to_try:
            try:
                response = self.client.models.generate_content(
                    model=model,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=0.3,
                        max_output_tokens=2000,
                    ),
                )
                if response.text:
                    self.last_provider = f"Gemini ({model})"
                    print(f"[Tier 2 Success] Answered by Gemini ({model})")
                    return response.text, None
            except Exception as e:
                print(f"[Tier 2 Gemini {model} skipped]: {e}")
                last_err = e
        return None, last_err

    def generate(self, user_query: str, history: list, rag_chunks: list = None):
        if not self.client and not self.groq_client:
            raise RuntimeError("Neither GROQ_API_KEY nor GEMINI_API_KEY is configured.")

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

        # Task-based routing:
        # - Document RAG queries -> Gemini first (large context window), Groq backup
        # - General chat queries -> Groq first (sub-second LPU speed), Gemini backup
        providers = (
            [self._call_gemini, self._call_groq]
            if rag_chunks
            else [self._call_groq, self._call_gemini]
        )

        last_err = None
        for call_fn in providers:
            reply, err = call_fn(system_instruction, full_prompt)
            if reply:
                return reply
            if err:
                last_err = err

        raise last_err or RuntimeError("All Tier 2 LLM providers failed.")
