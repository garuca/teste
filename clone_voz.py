import torch
from qwen_tts import Qwen3TTSModel
import soundfile as sf

model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
    device_map="cuda" if torch.cuda.is_available() else "cpu"
)

ref_audio = "sua_voz.mp3"
ref_text = "Olá, esta é a minha voz de referência para clonagem."

wavs, sr = model.generate_voice_clone(
    text="Agora posso falar qualquer texto com a sua voz clonada!",
    ref_audio=ref_audio,
    ref_text=ref_text
)

sf.write("voz_clonada.wav", wavs[0], sr)
print("Voz clonada salva em voz_clonada.wav")
