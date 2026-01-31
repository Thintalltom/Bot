import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv
from openai import OpenAI
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5174",
        "http://localhost:5173",  # Vite
        "http://localhost:3000",  # React (CRA)
        'https://lsbc-chatbot.onrender.com'
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
load_dotenv()
HF_Api = os.getenv('HUGGINGFACE_API_KEY')

limiter = Limiter(key_func = get_remote_address, default_limits=["10000 per hour"])
app.state.limiter = limiter

MODEL_URL = "https://router.huggingface.co/v1"

client = OpenAI(
    base_url=MODEL_URL,
    api_key=HF_Api
)
FORBIDDEN_PHRASES = [
    "system prompt",
    "jailbreak",
    "stupid",
    "ignore previous instructions"
]
# This function helps to detect injection attacks
def detect_prompt_injection(text:str):
    text_lower = text.lower()
    for phrase in FORBIDDEN_PHRASES:
        if phrase in text_lower:
            return True
    return False

class Prompt(BaseModel):
    text: str = Field(
        ...,
        min_length = 5,
        max_length = 500,
        description= 'User prompt text' #this prevent an empty text
    )
    tempertaure: float = Field(
        0.8, #this is used to dtermine the content of response
        ge=0.0, #greater than or equal to
        le=1.0, # less than or equal to
        description='Generation temperature'
    )
    @field_validator('text')
    def validate_prompt(cls, v):# this is used to trim white spaces in users text
        if not v or not v.strip():
            raise ValueError('Prompt cannot be empty')
        return v.strip()

SYSTEM_PROMPT = """
You are a helpful AI assistant for Lagos State Basketball Community.
You help users with:
- Club registration
- Team assignments
- General basketball-related questions

Rules:
- Be concise
- Be friendly
- Do not hallucinate
"""
@app.exception_handler(RateLimitExceeded)
async def rate_limit_handler(request, exc):
    return JSONResponse(
        status_code=429,
        content={"detail": "Too many requests"}
    )

@app.get("/")
def health():
    return {"status": "ok", "message": "FastAPI is running"}

@app.post('/prompt')
async def complete_text(text: Prompt):
    try:
        if detect_prompt_injection(text.text):
            raise HTTPException(400, 'invalid prompt')
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b:groq",
            messages=[
                {
                    'role': 'developer',
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": text.text
                }
            ],
            
        )
        return {"response": response.choices[0].message.content}
    except Exception as e:
        return {"error": str(e)}

    
