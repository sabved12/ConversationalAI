from fastapi import FastAPI
from transformers import pipeline

app = FastAPI()

model_pipeline = pipeline("text2text-generation", model="../results", device=0)

@app.post("/chat")
async def chat(input: str):
    response = model_pipeline(input, max_length=50)
    return {"response": response[0]["generated_text"]}