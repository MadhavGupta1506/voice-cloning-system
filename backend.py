import os
import time
import json
import asyncio
import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TTSRequest(BaseModel):
    text: str

# Serve frontend directory
app.mount("/frontend", StaticFiles(directory="frontend", html=True), name="frontend")

# Redirect root to frontend index.html
@app.get("/")
async def redirect_root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/frontend/index.html")

# Serve generated audio files
@app.get("/audio/{filename}")
async def get_audio(filename: str):
    if os.path.exists(filename):
        return FileResponse(filename, media_type="audio/wav")
    return {"error": "File not found"}, 404

@app.post("/api/tts")
async def generate_tts(request: TTSRequest):
    async def event_generator():
        start_time_total = time.time()
        try:
            # We securely bridge the connection to the external tts_env here via HTTP pipe!
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream(
                    'POST', 
                    'http://127.0.0.1:8001/generate', 
                    json={"text": request.text}
                ) as response:
                    async for line in response.aiter_lines():
                        if line:
                            data_obj = json.loads(line)
                            file_name = data_obj["file_name"]
                            chunk_text = data_obj["chunk_text"]
                            processing_time = data_obj["processing_time"]
                            
                            current_time = time.time()
                            total_elapsed_so_far = round(current_time - start_time_total, 3)
                            
                            sse_data = {
                                "file_url": f"/audio/{file_name}",
                                "chunk_text": chunk_text,
                                "processing_time": processing_time,
                                "total_elapsed_so_far": total_elapsed_so_far
                            }
                            
                            # Print confirmation locally on proxy server terminal
                            print(f"[API] Bridged chunk {file_name} successfully out to browser", flush=True)
                            
                            # Yield SSE chunk onward to frontend
                            yield f"data: {json.dumps(sse_data)}\n\n"
                            
            # Trigger completely finish
            yield f"event: done\ndata: {json.dumps({'status': 'completed'})}\n\n"
        except Exception as e:
            print(f"Error bridging to TTS Server: {e}")
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
