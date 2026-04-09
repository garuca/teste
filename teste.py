import torch
from qwen_tts import Qwen3TTSModel
import soundfile as sf

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cuda" if torch.cuda.is_available() else "cpu"
)

wavs, sr = model.generate_custom_voice(
    text="Somos a Aspec soluções e tecnologia, em que podemos te ajudar hoje?",
    language="portuguese",
    speaker="ryan"
)

sf.write("saida_qwen3.wav", wavs[0], sr)
print("Áudio salvo em saida_qwen3.wav")
