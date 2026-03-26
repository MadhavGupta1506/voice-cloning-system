import os
import time
import json
import asyncio
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Import our modified function from new.py
from new import speech_generation, speaker_wav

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
        # speech_generation is a synchronous generator
        # It yields (file_name, chunk_text, processing_time)
        # Note: Since TTS inference is blocking, this logic expects the frontend stream
        # to push chunks out exactly when inference finishes for each sentence.
        try:
            for file_name, chunk_text, processing_time in speech_generation(request.text, speaker_wav):
                current_time = time.time()
                total_elapsed_so_far = round(current_time - start_time_total, 3)
                
                data = {
                    "file_url": f"/audio/{file_name}",
                    "chunk_text": chunk_text,
                    "processing_time": processing_time,
                    "total_elapsed_so_far": total_elapsed_so_far
                }
                
                print(f"[Terminal Log] Chunk queued: {file_name} | Gen Time: {processing_time}s | Elapsed Overall: {total_elapsed_so_far}s", flush=True)

                # Yield SSE chunk
                yield f"data: {json.dumps(data)}\n\n"
                
                # Brief sleep to yield control
                await asyncio.sleep(0.01)
                
            # Yield completion event
            yield f"event: done\ndata: {json.dumps({'status': 'completed'})}\n\n"
        except Exception as e:
            yield f"event: error\ndata: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend:app", host="0.0.0.0", port=8000, reload=True)
