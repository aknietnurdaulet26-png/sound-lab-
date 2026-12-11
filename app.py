"""
№14 тәжірибелік жұмыс: Дыбыс толқындары мен жиілікті цифрлық зерттеу.
Іске қосу: streamlit run app.py
"""
import io
import wave

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

SR = 44100
V_SOUND = 343.0

st.set_page_config(page_title="Дыбыс зертханасы", page_icon="🔊", layout="wide")


def make_wave(kind, f, a, t):
    phase = 2 * np.pi * f * t
    if kind == "Синусоида":
        return a * np.sin(phase)
    if kind == "Тікбұрышты":
        return a * np.sign(np.sin(phase))
    if kind == "Үшбұрышты":
        return a * (2 / np.pi) * np.arcsin(np.sin(phase))
    if kind == "Ара тәрізді":
        return a * 2 * (f * t - np.floor(0.5 + f * t))
    return np.zeros_like(t)


def to_wav(y):
    peak = max(float(np.max(np.abs(y))), 1e-9)
    normalized = np.clip(y / peak, -1, 1)
    data = (normalized * 32767 * 0.8).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SR)
        wav.writeframes(data.tobytes())
    return buf.getvalue()


def spectrum(y):
    n = len(y)
    window = np.hanning(n)
    coherent_gain = np.sum(window) / n
    values = np.abs(np.fft.rfft(y * window)) * 2 / (n * coherent_gain)
    values[0] /= 2
    if n % 2 == 0:
        values[-1] /= 2
    freqs = np.fft.rfftfreq(n, 1 / SR)
    return freqs, values


st.title("🔊 Дыбыс толқындары мен жиілікті цифрлық зерттеу")
st.caption("Толқын параметрлерін өзгертіңіз, уақыттық графикті, FFT спектрін және соғу құбылысын зерттеңіз.")

with st.sidebar:
    st.header("⚙️ Параметрлер")
    mode = st.radio("Режим", ["Бір толқын", "Екі толқын (соғу)"])
    kind = st.selectbox("Толқын пішіні", ["Синусоида", "Тікбұрышты", "Үшбұрышты", "Ара тәрізді"])
    f1 = st.slider("Жиілік f₁, Гц", 20, 2000, 440, 1)
    amplitude = st.slider("Амплитуда A", 0.1, 1.0, 1.0, 0.1)
    window_ms = st.slider("Графиктегі уақыт аралығы, мс", 2, 100, 10, 1)
    f2 = f1
    if mode == "Екі толқын (соғу)":
        f2 = st.slider("Екінші жиілік f₂, Гц", 20, 2000, min(2000, f1 + 4), 1)

duration = 2.0
t = np.arange(int(SR * duration)) / SR
wave1 = make_wave(kind, f1, amplitude, t)
if mode == "Екі толқын (соғу)":
    wave2 = make_wave(kind, f2, amplitude, t)
    y = (wave1 + wave2) / 2
else:
    y = wave1

period = 1 / f1
omega = 2 * np.pi * f1
wavelength = V_SOUND / f1

c1, c2, c3, c4 = st.columns(4)
c1.metric("Жиілік f₁", f"{f1} Гц")
c2.metric("Период T = 1/f", f"{period * 1000:.3f} мс")
c3.metric("Циклдік жиілік ω", f"{omega:.1f} рад/с")
c4.metric("Толқын ұзындығы λ", f"{wavelength:.3f} м")

if mode == "Екі толқын (соғу)":
    beat_frequency = abs(f1 - f2)
    b1, b2, b3 = st.columns(3)
    b1.metric("Соғу жиілігі", f"{beat_frequency} Гц")
    b2.metric("Соғу периоды", f"{1 / beat_frequency:.3f} с" if beat_frequency else "Анықталмайды")
    b3.metric("Орташа жиілік", f"{(f1 + f2) / 2:.1f} Гц")

left, right = st.columns(2)
with left:
    st.subheader("📈 Толқын графигі y(t)")
    count = max(2, int(SR * window_ms / 1000))
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(t[:count] * 1000, y[:count], color="#2878B5", linewidth=1.5)
    ax.set_xlabel("Уақыт t, мс")
    ax.set_ylabel("Амплитуда")
    ax.set_ylim(-1.15, 1.15)
    ax.grid(alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with right:
    st.subheader("📊 Жиілік спектрі (FFT)")
    freqs, amplitudes = spectrum(y)
    fig2, ax2 = plt.subplots(figsize=(7, 3.5))
    if mode == "Екі толқын (соғу)":
        low = max(0, min(f1, f2) - 20)
        high = max(f1, f2) + 20
    else:
        low, high = 0, min(10000, max(2000, 6 * f1))
    visible = (freqs >= low) & (freqs <= high)
    ax2.plot(freqs[visible], amplitudes[visible], color="#D9534F", linewidth=1.2)
    ax2.set_xlabel("Жиілік, Гц")
    ax2.set_ylabel("Амплитуда")
    ax2.grid(alpha=0.3)
    st.pyplot(fig2, use_container_width=True)
    plt.close(fig2)

st.subheader("🎧 Дыбысты тыңдау")
st.audio(to_wav(y), format="audio/wav")

st.subheader("🔍 Спектрдегі негізгі шыңдар")
indices = np.argsort(amplitudes)[::-1]
peaks = []
for index in indices:
    if amplitudes[index] < 0.01:
        break
    if all(abs(freqs[index] - peak[0]) > 1.5 for peak in peaks):
        peaks.append((freqs[index], amplitudes[index]))
    if len(peaks) >= 8:
        break
peaks.sort(key=lambda item: item[0])
if peaks:
    st.dataframe(
        [{"Жиілік, Гц": round(float(freq), 1),
          "Амплитуда": round(float(amp), 3),
          "f / f₁ қатынасы": round(float(freq / f1), 2)}
         for freq, amp in peaks],
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Спектрден негізгі шыңдар анықталмады.")

with st.expander("📘 Формулалар"):
    st.latex(r"y(t) = A\sin(2\pi f t)")
    st.latex(r"T=\frac{1}{f},\qquad \omega=2\pi f,\qquad \lambda=\frac{v}{f}")
    st.latex(r"f_{\text{соғу}}=|f_1-f_2|")
    st.write("Ауадағы дыбыс жылдамдығы: v ≈ 343 м/с (20 °C). FFT — сигналдың жиілік құрамын анықтайтын жылдам Фурье түрлендіруі.")

st.caption("№14 тәжірибелік жұмыс • Python • Streamlit • NumPy • Matplotlib")
