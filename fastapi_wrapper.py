from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import time
from call_groq import call_groq

app = FastAPI(title="Hospitality Reflection")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ReflectionRequest(BaseModel):
    query: str

class ReflectionResponse(BaseModel):
    initial_answer: str
    critique: str
    refined_answer: str
    elapsed_time: float

@app.post("/reflect", response_model=ReflectionResponse)
async def reflect_endpoint(request: ReflectionRequest):
    start_time = time.time()

    # Step 1: Generate initial answer
    initial_prompt = f"""You are a helpful hospitality advisor. Answer the following query concisely (2-3 sentences).

Query: {request.query}"""
    initial = call_groq(initial_prompt, node_name="INITIAL")

    # Step 2: Critique the initial answer
    critique_prompt = f"""You are a critical reviewer. Find flaws, missing information, or ways to improve the following answer.

Query: {request.query}
Answer: {initial}

Provide a short critique (2-3 sentences)."""
    critique = call_groq(critique_prompt, node_name="CRITIQUE")

    # Step 3: Generate refined answer
    refine_prompt = f"""Based on the critique, rewrite the answer to be more helpful, accurate, and complete.

Original query: {request.query}
Original answer: {initial}
Critique: {critique}

Write an improved answer (2-3 sentences)."""
    refined = call_groq(refine_prompt, node_name="REFINE")

    elapsed = time.time() - start_time
    return ReflectionResponse(
        initial_answer=initial,
        critique=critique,
        refined_answer=refined,
        elapsed_time=elapsed
    )

@app.get("/health")
async def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)