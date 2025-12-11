import os
import whisper
from moviepy import VideoFileClip
from transformers import pipeline

# === CONFIGURAÇÕES ===
CAMINHO_VIDEO = "reuniao.mp4"
CAMINHO_AUDIO = "audio.wav"
ARQ_TRANSCRICAO = "transcricao.txt"
ARQ_RESUMO = "resumo.txt"

try:
    print("🎙️ Extraindo áudio...")
    video = VideoFileClip(CAMINHO_VIDEO)
    video.audio.write_audiofile(CAMINHO_AUDIO)
except Exception as e:
    print("❌ Erro ao extrair áudio do vídeo:")
    print(e)
    exit(1)

try:
    print("🧠 Carregando modelo Whisper...")
    model = whisper.load_model("base")

    print("🧠 Transcrevendo áudio...")
    result = model.transcribe(CAMINHO_AUDIO)

    with open(ARQ_TRANSCRICAO, "w", encoding="utf-8") as f:
        f.write(result["text"])
except Exception as e:
    print("❌ Erro na transcrição com Whisper:")
    print(e)
    exit(2)

try:
    print("✂️ Gerando resumo com Transformers...")
    summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

    texto = result["text"]
    MAX_TOKENS = 1024
    blocos = [texto[i:i+MAX_TOKENS] for i in range(0, len(texto), MAX_TOKENS)]

    resumos = []
    for bloco in blocos:
        output = summarizer(bloco, max_length=150, min_length=50, do_sample=False)
        resumos.append(output[0]['summary_text'])

    with open(ARQ_RESUMO, "w", encoding="utf-8") as f:
        f.write("\n\n".join(resumos))

except Exception as e:
    print("❌ Erro ao gerar resumo:")
    print(e)
    exit(3)

print("\n✅ Transcrição salva em:", ARQ_TRANSCRICAO)
print("✅ Resumo salvo em:", ARQ_RESUMO)
