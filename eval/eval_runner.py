import os
import sys
import json
import httpx
import asyncio
import traceback
from google import genai
from google.genai import types

# --- FIX PYTHON PATH TO FIND ROOT CONFIG ---
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)
# -------------------------------------------

# Now we can safely import settings from the root config.py
from backend.app.core.config import settings

# Initialize Gemini Client using the settings from config.py
try:
    client_llm = genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(
            timeout=60_000,
            retry_options=types.HttpRetryOptions(
                attempts=5,
                initial_delay=1.0,
                max_delay=30.0,
                http_status_codes=[408, 429, 500, 502, 503, 504],
            ),
        ),
    )
except Exception as e:
    client_llm = None
    print(f"⚠️ Warning: Failed to initialize Gemini Client: {e}")

async def evaluate_with_llm(query: str, retrieved_sources: list, system_answer: str, ground_truth: str) -> dict:
    """
    Uses Gemini as an LLM judge to evaluate three core RAG metrics:
    1. Faithfulness: Response derived strictly from context without hallucinations.
    2. Answer Relevance: Response directly addresses the query.
    3. Ground Truth Match: System answer aligns with the expected benchmark ground truth.
    """
    if not client_llm:
        return {
            "faithfulness": "N/A", 
            "relevance": "N/A", 
            "ground_truth_match": "N/A", 
            "reason": "Gemini Client not initialized"
        }

    context_text = "\n".join(
        src.get("content") or src.get("document", "")
        for src in retrieved_sources
    )
    
    prompt = f"""
You are an expert RAG system evaluator. Evaluate the system's response based on the provided context, user query, and benchmark ground truth.

[User Query]: {query}
[Retrieved Context]: {context_text}
[Benchmark Ground Truth]: {ground_truth}
[System Response]: {system_answer}

Provide your evaluation in strict JSON format with the following keys:
1. "faithfulness": "Yes" or "No" (Is the response derived entirely from the retrieved context without hallucination?)
2. "relevance": "Yes" or "No" (Does the response directly answer the user query?)
3. "ground_truth_match": "Yes" or "No" (Does the system response correctly convey the core facts found in the benchmark ground truth?)
4. "reasoning": A brief explanation for the scores.

JSON Output:
"""

    try:
        response = client_llm.models.generate_content(
            model="gemini-3.6-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                thinking_config=types.ThinkingConfig(thinking_budget=0),  
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )
        )
        text_res = response.text.strip()
        
        if "```json" in text_res:
            text_res = text_res.split("```json")[1].split("```")[0].strip()
        elif "```" in text_res:
            text_res = text_res.split("```")[1].split("```")[0].strip()
            
        return json.loads(text_res)
    except Exception as e:
        return {
            "faithfulness": "Error", 
            "relevance": "Error", 
            "ground_truth_match": "Error", 
            "reason": str(e)
        }

async def run_evaluation():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "dataset.jsonl")
    
    eval_cases = []
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    eval_cases.append(json.loads(line.strip()))
    except FileNotFoundError:
        print(f"❌ Dataset file not found at path: {dataset_path}")
        return

    print(f"🚀 Starting LLM-as-a-Judge Evaluation for {len(eval_cases)} test cases...\n")

    # Define API endpoint using settings or fallback default
    api_url = getattr(settings, "API_URL", "http://127.0.0.1:8000/rag/chat")

    async with httpx.AsyncClient(timeout=300.0) as http_client:
        for idx, case in enumerate(eval_cases, start=1):
            query = case["question"]
            ground_truth = case["ground_truth"]
            
            print("=" * 70)
            print(f"🔍 Test Case #{idx}")
            print(f"❓ Question: {query}")
            print(f"🎯 Ground Truth: {ground_truth}")

            payload = {
                "query": query,
                "history": [],
                "n_results": 5
            }
            
            try:
                response = await http_client.post(api_url, json=payload)
                if response.status_code == 200:
                    data = response.json()
                    answer = data.get("answer", "")
                    sources = data.get("sources", [])
                    
                    print(f"🤖 System Response: {answer}")
                    print(f"📚 Retrieved Sources Count: {len(sources)}")
                    
                    print("⚖️ Running LLM Judge evaluation against Ground Truth...")
                    eval_result = await evaluate_with_llm(query, sources, answer, ground_truth)
                    
                    print(f"   - Faithfulness: {eval_result.get('faithfulness')}")
                    print(f"   - Relevance: {eval_result.get('relevance')}")
                    print(f"   - Ground Truth Match: {eval_result.get('ground_truth_match')}")
                    print(f"   - Reasoning: {eval_result.get('reasoning', eval_result.get('reason', ''))}")
                    print("-" * 70 + "\n")
                else:
                    print(f"❌ Request failed with status code: {response.status_code} - {response.text}\n")
            except Exception as e:
                print("❌ An error occurred while connecting to the server:")
                traceback.print_exc()
                print("\n")

if __name__ == "__main__":
    asyncio.run(run_evaluation())