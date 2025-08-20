# main.py

import os
import json
from datetime import datetime
from typing import Dict, Any, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Body, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Google Gemini
from google import genai
from google.genai import types

# ---------- Config ----------
DATASET_FILE = "qa_dataset.json"
DOC_DIRECTORY = "."  # put your .txt domain files here (e.g., dermatology.txt, cardiology.txt)

# ---------- Storage helpers ----------
def load_dataset() -> Dict[str, Any]:
    if os.path.exists(DATASET_FILE):
        with open(DATASET_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_dataset(dataset: Dict[str, Any]) -> None:
    with open(DATASET_FILE, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

def load_documents_to_dict(directory_path: str) -> Dict[str, str]:
    documents = {}
    for filename in os.listdir(directory_path):
        if filename.endswith(".txt"):
            tag = os.path.splitext(filename)[0]
            filepath = os.path.join(directory_path, filename)
            with open(filepath, "r", encoding="utf-8") as f:
                documents[tag] = f.read()
    return documents

# ---------- Gemini calls ----------
def predict_tag_with_gemini(client, question: str, tags: List[str]) -> str:
    # If no tags available, default to general_health
    if not tags:
        return "general_health"

    tags_list = ", ".join(tags)
    prompt = f"""
    Given the user's question, identify the most relevant medical specialty
    from the following list. Respond with ONLY the specialty.

    Question: "{question}"

    Available Specialties: [{tags_list}]
    """
    try:
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        predicted_tag = (response.text or "").strip().lower()
        for tag in tags:
            if tag.lower() in predicted_tag:
                return tag
        return "general_health"
    except Exception:
        return "general_health"

def get_answer_with_gemini(client, question: str, context: str) -> str:
    prompt = f"""
    Please answer the user's question using ONLY the information in 'Context'.
    Do not use external knowledge. If the answer is not found in the context,
    reply that you cannot answer based on the provided information.

    Context:
    ---
    {context}
    ---

    Question: {question}
    """
    try:
        response = client.models.generate_content(model="gemini-2.5-pro", contents=prompt)
        return (response.text or "").strip()
    except Exception:
        return "Sorry, I encountered an error while generating the answer."

def web_search(client, query: str) -> str:
    try:
        grounding_tool = types.Tool(google_search=types.GoogleSearch())
        config = types.GenerateContentConfig(tools=[grounding_tool])
        response = client.models.generate_content(
            model="gemini-2.5-flash", contents=query, config=config
        )
        return (response.text or "").strip()
    except Exception as e:
        return f"Error during web search: {e}"

# ---------- FastAPI setup ----------
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Error: GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=api_key)
documents_dict: Dict[str, str] = load_documents_to_dict(DOC_DIRECTORY)
dataset: Dict[str, Any] = load_dataset()
available_tags: List[str] = list(documents_dict.keys())

app = FastAPI(title="Medical Q&A Chatbot (Gemini + FastAPI)", version="1.0.0")

# (Optional) enable CORS for local dev / web clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten for prod
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# In-memory conversation history (kept simple)
conversation_history: List[Dict[str, Any]] = []

# ---------- Pydantic models ----------
class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1)

class AskResponse(BaseModel):
    answer: str
    tag: Optional[str] = None
    source: Optional[str] = None
    cached: bool = False

class SatisfactionRequest(BaseModel):
    question: str = Field(..., min_length=1)
    satisfied: bool

class HistoryItem(BaseModel):
    question: str
    answer: str
    tag: Optional[str]
    source: Optional[str]
    timestamp: str

# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok", "docs_loaded": len(documents_dict), "cache_size": len(dataset)}

@app.post("/ask", response_model=AskResponse)
def ask_question(req: QuestionRequest):
    user_input = req.question.strip()

    if not documents_dict:
        raise HTTPException(status_code=500, detail="No .txt documents found. Place your domain files next to main.py.")

    # Step 0: Check dataset (memory)
    if user_input in dataset:
        entry = dataset[user_input]
        conversation_history.append({
            "question": user_input,
            "answer": entry.get("answer", ""),
            "tag": entry.get("tag"),
            "source": entry.get("source"),
            "timestamp": datetime.utcnow().isoformat()
        })
        return AskResponse(
            answer=entry.get("answer", ""),
            tag=entry.get("tag"),
            source=entry.get("source"),
            cached=True
        )

    # Step 1: Predict tag
    predicted_tag = predict_tag_with_gemini(client, user_input, available_tags)

    # Step 2: Get context
    document_context = documents_dict.get(predicted_tag)
    if not document_context:
        # fallback if tag not found
        document_context = documents_dict.get("general_health", "")

    # Step 3: Answer from document
    answer = get_answer_with_gemini(client, user_input, document_context)

    # Save memory + history
    dataset[user_input] = {"answer": answer, "tag": predicted_tag, "source": "document"}
    save_dataset(dataset)

    conversation_history.append({
        "question": user_input,
        "answer": answer,
        "tag": predicted_tag,
        "source": "document",
        "timestamp": datetime.utcnow().isoformat()
    })

    return AskResponse(answer=answer, tag=predicted_tag, source="document", cached=False)

@app.post("/feedback", response_model=AskResponse)
def feedback(req: SatisfactionRequest):
    user_input = req.question.strip()

    if req.satisfied:
        conversation_history.append({
            "question": user_input,
            "answer": dataset.get(user_input, {}).get("answer", ""),
            "tag": dataset.get(user_input, {}).get("tag"),
            "source": dataset.get(user_input, {}).get("source"),
            "timestamp": datetime.utcnow().isoformat(),
        })
        return AskResponse(
            answer="Thanks for your feedback! Glad you’re satisfied.",
            tag=None,
            source=None,
            cached=False
        )

    # Not satisfied → do web search
    web_result = web_search(client, user_input)

    # Save web result as the updated answer
    dataset[user_input] = {"answer": web_result, "tag": "web_search", "source": "web"}
    save_dataset(dataset)

    conversation_history.append({
        "question": user_input,
        "answer": web_result,
        "tag": "web_search",
        "source": "web",
        "timestamp": datetime.utcnow().isoformat()
    })

    return AskResponse(answer=web_result, tag="web_search", source="web", cached=False)

@app.get("/history", response_model=List[HistoryItem])
def history(limit: int = 50):
    return [
        HistoryItem(
            question=entry["question"],
            answer=entry["answer"],
            tag=entry.get("tag"),
            source=entry.get("source"),
            timestamp=entry["timestamp"],
        )
        for entry in conversation_history[-limit:]
    ]

@app.post("/reload-docs")
def reload_docs():
    """Reload .txt documents without restarting the server."""
    global documents_dict, available_tags
    documents_dict = load_documents_to_dict(DOC_DIRECTORY)
    available_tags = list(documents_dict.keys())
    return {"docs_loaded": len(documents_dict), "available_tags": available_tags}
