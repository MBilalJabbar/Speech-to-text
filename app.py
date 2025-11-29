import whisper
import subprocess
import os
from flask import Flask, request, render_template

app = Flask(__name__)
model = whisper.load_model("base")  # much faster than "small"

# Ensure uploads folder exists
if not os.path.exists("uploads"):
    os.makedirs("uploads")

def split_audio_ffmpeg(input_path, chunk_minutes=5):
    chunk_length = chunk_minutes * 60
    output_pattern = "uploads/chunk_%03d.wav"
    
    # Fastest splitting method
    command = [
        "ffmpeg", "-i", input_path,
        "-f", "segment",
        "-segment_time", str(chunk_length),
        "-acodec", "pcm_s16le",  # Ensure it's wav
        "-ar", "16000",          # Optional: downsample to 16kHz
        output_pattern
    ]
    
    try:
        subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error during ffmpeg processing: {e}")
        return []

    # Return chunk list
    files = sorted(
        [f"uploads/{f}" for f in os.listdir("uploads") if f.startswith("chunk_")]
    )
    return files

def transcribe_audio_chunks(file_path):
    chunks = split_audio_ffmpeg(file_path)
    final_text = []

    for chunk in chunks:
        result = model.transcribe(
            chunk,
            fp16=False,  # Set to True if using GPU
            temperature=0,
            no_speech_threshold=0.3
        )
        final_text.append(result["text"])
        os.remove(chunk)  # cleanup

    # Optionally, cleanup the uploads folder after transcription
    cleanup_uploads()

    return " ".join(final_text)

def cleanup_uploads():
    for file in os.listdir("uploads"):
        if file.startswith("chunk_"):
            os.remove(os.path.join("uploads", file))

@app.route("/", methods=["GET", "POST"])
def index():
    text = ""
    if request.method == "POST":
        file = request.files["audio"]
        filepath = os.path.join("uploads", file.filename)
        file.save(filepath)

        text = transcribe_audio_chunks(filepath)

    return render_template("index.html", text=text)

if __name__ == "__main__":
    app.run(debug=True)
