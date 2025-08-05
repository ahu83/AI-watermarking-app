import numpy as np
import soundfile
import torch
import wavmark
import os
import io
file_path = r"C:\Users\Ahzam\Downloads\example.wav"


def watermark_audio(model, audio_clips, payload=None ):
    if payload == None:
        payload = np.array([1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1], int)

    watermarked_audio = []

    for audio_clip in audio_clips:
        processed_clip, _ = wavmark.encode_watermark(model, audio_clip, payload, show_progress=True)
        watermarked_audio.append(processed_clip)

    return watermarked_audio

def decode_watermark(model, audio_clips):
    decoded_payloads = []

    for audio_clip in audio_clips:
        processed_clip, _ = wavmark.decode_watermark(model, audio_clip, show_progress=True)
        decoded_payloads.append(processed_clip)

    return decoded_payloads

def calculate_error(decoded_payloads, payload):
    BER_list = []
    for decoded_payload in decoded_payloads:
        BER = (payload != decoded_payload).mean() * 100
        BER_list.append(BER)

    return BER

def read_uploaded_audio(uploaded_file):
    audio_bytes = uploaded_file.read()
    audio_buffer = io.BytesIO(audio_bytes)
    signal, sample_rate = soundfile.read(audio_buffer)
    return signal, sample_rate


# 1.load model
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
model = wavmark.load_model().to(device)

signal, sample_rate = soundfile.read(file_path)

testclips = [signal, signal, signal]

watermarked_audio = watermark_audio(model, testclips)
decoded_payloads = decode_watermark(model, watermarked_audio)
print(decoded_payloads)
BER_list = calculate_error(decoded_payloads, np.array([1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1], int))
print(BER_list)

"""# 2.create 16-bit payload
payload = np.random.choice([0, 1], size=16)
print("Payload:", payload)

# 3.read host audio
# the audio should be a single-channel 16kHz wav, you can read it using soundfile:

# Otherwise, you can use the following function to convert the host audio to single-channel 16kHz format:
# from wavmark.utils import file_reader
# signal = file_reader.read_as_single_channel("example.wav", aim_sr=16000)

# 4.encode watermark
watermarked_signal, _ = wavmark.encode_watermark(model, signal, payload, show_progress=True)
# you can save it as a new wav:
# soundfile.write("output.wav", watermarked_signal, 16000)

# 5.decode watermark
payload_decoded, _ = wavmark.decode_watermark(model, watermarked_signal, show_progress=True)
BER = (payload != payload_decoded).mean() * 100

print(payload_decoded)"""

