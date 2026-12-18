from fastapi import FastAPI
from pydantic import BaseModel
from backend.chatbot.chatbot import ask_chat_bot
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "https://ankit-verma23-portfolio.vercel.app/"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "message" : "server started!!",
    }
    
class ChatRequest(BaseModel):
    question : str
    
@app.post("/chat")
def chat(request: ChatRequest):
    return StreamingResponse(
        ask_chat_bot(request.question),
        media_type="text/plain"
    )