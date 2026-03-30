from flask import Flask, request, Response
import json

# Import the massive TTS generation securely isolated from FastAPI here!
from speech_gen import speech_generation, speaker_wav

app = Flask(__name__)

@app.route('/generate', methods=['POST'])
def generate():
    data = request.json
    text = data.get('text', '')
    
    # We yield ndjson streams line by line to the pipeline so the web API can grab them instantly
    def generate_stream():
        for file_name, chunk_text, processing_time in speech_generation(text, speaker_wav):
            data_obj = {
                "file_name": file_name,
                "chunk_text": chunk_text,
                "processing_time": processing_time
            }
            yield f"{json.dumps(data_obj)}\n"

    return Response(generate_stream(), mimetype='application/x-ndjson')

if __name__ == '__main__':
    print("====================================")
    print("TTS Sub-Server active on Port 8001!")
    print("Waiting for streaming requests...")
    print("====================================")
    
    # Needs to be threaded or process blocked appropriately. Local testing handles it efficiently.
    app.run(port=8001, debug=False, threaded=True)
