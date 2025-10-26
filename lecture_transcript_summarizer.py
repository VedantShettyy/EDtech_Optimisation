import whisper
from transformers import pipeline

def transcribe_audio(audio_path):
    model = whisper.load_model("base")
    result = model.transcribe(audio_path)
    return result['text']

def summarize_text(text):
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    summary = summarizer(text, max_length=150, min_length=40, do_sample=False)
    return summary[0]['summary_text']

if __name__ == "__main__":
    audio_path = 'lecture.mp3'
    transcript = transcribe_audio(audio_path)
    summary = summarize_text(transcript)
    print("Transcript:", transcript)
    print("Summary:", summary)
