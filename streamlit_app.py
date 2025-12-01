import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.io import wavfile
import librosa
import librosa.display
import io
import warnings
from matplotlib.patches import Circle
warnings.filterwarnings('ignore')

# Try to import sounddevice (not available on Streamlit Cloud)
try:
    import sounddevice as sd
    SOUNDDEVICE_AVAILABLE = True
except ImportError:
    SOUNDDEVICE_AVAILABLE = False
    sd = None

# Page configuration
st.set_page_config(
    page_title="Advanced LPC Speech Analysis",
    page_icon="🎤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.8rem;
        font-weight: bold;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #1f77b4, #ff7f0e);
        color: white;
        font-weight: bold;
        border: none;
        border-radius: 5px;
        padding: 0.5rem;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.02);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<h1 class="main-header">🎤 Advanced LPC Speech Analysis & Processing</h1>', unsafe_allow_html=True)

# Initialize session state
if 'audio_data' not in st.session_state:
    st.session_state.audio_data = None
if 'sample_rate' not in st.session_state:
    st.session_state.sample_rate = 8000
if 'lpc_coeffs' not in st.session_state:
    st.session_state.lpc_coeffs = None
if 'reconstructed_signal' not in st.session_state:
    st.session_state.reconstructed_signal = None
if 'auto_analyze' not in st.session_state:
    st.session_state.auto_analyze = False

# ============================================================================
# ADVANCED ANALYSIS FUNCTIONS
# ============================================================================

def autocorrelation(x, max_lag):
    """Compute autocorrelation function"""
    n = len(x)
    r = np.zeros(max_lag + 1)
    for lag in range(max_lag + 1):
        r[lag] = np.sum(x[:n-lag] * x[lag:])
    return r

def levinson_durbin(r, order):
    """Levinson-Durbin recursion for LPC coefficients"""
    a = np.zeros(order + 1)
    e = np.zeros(order + 1)

    a[0] = 1.0
    e[0] = r[0]

    for i in range(1, order + 1):
        lambda_val = 0
        for j in range(i):
            lambda_val += a[j] * r[i - j]
        lambda_val = -lambda_val / e[i - 1]

        a_prev = a.copy()
        for j in range(1, i):
            a[j] = a_prev[j] + lambda_val * a_prev[i - j]
        a[i] = lambda_val
        e[i] = e[i - 1] * (1 - lambda_val ** 2)

    return a[1:], e[order]

def lpc_analysis(signal_data, order=12, frame_size=240):
    """Perform LPC analysis"""
    start_idx = len(signal_data) // 2 - frame_size // 2
    frame = signal_data[start_idx:start_idx + frame_size]

    window = np.hamming(frame_size)
    windowed_frame = frame * window

    r = autocorrelation(windowed_frame, order)
    lpc_coeffs, prediction_error = levinson_durbin(r, order)

    return lpc_coeffs, prediction_error

def reconstruct_signal(original, lpc_coeffs, prediction_error_gain):
    """Reconstruct signal using LPC coefficients"""
    order = len(lpc_coeffs)
    reconstructed = np.zeros(len(original))
    gain = np.sqrt(prediction_error_gain)

    for i in range(order, len(original)):
        prediction = 0
        for j in range(order):
            prediction += lpc_coeffs[j] * reconstructed[i - j - 1]
        excitation = (original[i] - prediction) * gain
        reconstructed[i] = prediction + excitation

    return reconstructed

def calculate_mse(original, reconstructed):
    """Calculate Mean Squared Error"""
    min_len = min(len(original), len(reconstructed))
    mse = np.mean((original[:min_len] - reconstructed[:min_len]) ** 2)
    return mse

def calculate_snr(original, reconstructed):
    """Calculate Signal-to-Noise Ratio"""
    min_len = min(len(original), len(reconstructed))
    signal_power = np.mean(original[:min_len] ** 2)
    noise_power = np.mean((original[:min_len] - reconstructed[:min_len]) ** 2)
    if noise_power > 0:
        snr_db = 10 * np.log10(signal_power / noise_power)
    else:
        snr_db = np.inf
    return snr_db

def detect_pitch(audio, sr, fmin=50, fmax=400):
    """Detect fundamental frequency (pitch)"""
    pitches, magnitudes = librosa.piptrack(y=audio, sr=sr, fmin=fmin, fmax=fmax)
    pitch_values = []
    for t in range(pitches.shape[1]):
        index = magnitudes[:, t].argmax()
        pitch = pitches[index, t]
        if pitch > 0:
            pitch_values.append(pitch)
    if len(pitch_values) > 0:
        return np.mean(pitch_values)
    return 0

def find_formants(lpc_coeffs, sr):
    """Find formant frequencies from LPC coefficients"""
    # Convert LPC coefficients to filter
    a = np.concatenate([[1], -lpc_coeffs])
    roots = np.roots(a)
    roots = roots[np.imag(roots) >= 0]
    angles = np.angle(roots)
    frequencies = sorted(angles * (sr / (2 * np.pi)))
    formants = [f for f in frequencies if 50 < f < 4000][:5]  # First 5 formants
    return formants

def compute_spectral_features(audio, sr):
    """Compute spectral features"""
    # Zero crossing rate
    zcr = np.mean(librosa.feature.zero_crossing_rate(audio)[0])
    
    # Spectral centroid
    spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
    spectral_centroid = np.mean(spectral_centroids)
    
    # Spectral rolloff
    spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=sr)[0])
    
    # MFCC
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
    mfcc_mean = np.mean(mfccs, axis=1)
    
    return {
        'zcr': zcr,
        'spectral_centroid': spectral_centroid,
        'spectral_rolloff': spectral_rolloff,
        'mfcc': mfcc_mean
    }

def generate_synthetic_speech(duration=1.5, sr=8000, pitch=120):
    """Generate synthetic speech-like signal"""
    t = np.linspace(0, duration, int(sr * duration))

    # Fundamental frequency with harmonics
    signal_data = 0.5 * np.sin(2 * np.pi * pitch * t)
    signal_data += 0.3 * np.sin(2 * np.pi * pitch * 2 * t)
    signal_data += 0.2 * np.sin(2 * np.pi * pitch * 3 * t)
    signal_data += 0.1 * np.sin(2 * np.pi * pitch * 4 * t)

    # Add formant-like resonances
    signal_data += 0.15 * np.sin(2 * np.pi * 800 * t)
    signal_data += 0.1 * np.sin(2 * np.pi * 1200 * t)
    signal_data += 0.08 * np.sin(2 * np.pi * 2400 * t)

    # Add noise for naturalness
    signal_data += 0.05 * np.random.randn(len(t))

    # Apply envelope
    envelope = np.exp(-3 * t) + 0.3
    signal_data = signal_data * envelope

    return signal_data, sr

def plot_pole_zero(lpc_coeffs, sr):
    """Plot pole-zero diagram"""
    a = np.concatenate([[1], -lpc_coeffs])
    roots = np.roots(a)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Unit circle
    circle = Circle((0, 0), 1, fill=False, color='black', linestyle='--', linewidth=1)
    ax.add_patch(circle)
    
    # Plot poles
    poles = roots[np.abs(roots) < 1.5]  # Filter stable poles
    ax.plot(np.real(poles), np.imag(poles), 'x', markersize=10, color='red', label='Poles')
    
    # Plot zeros (at origin for all-pole filter)
    ax.plot(0, 0, 'o', markersize=8, color='blue', label='Zero')
    
    ax.set_xlim(-1.5, 1.5)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect('equal')
    ax.grid(True, alpha=0.3)
    ax.set_xlabel('Real Part')
    ax.set_ylabel('Imaginary Part')
    ax.set_title('Pole-Zero Plot (LPC Filter)', fontsize=14, fontweight='bold')
    ax.legend()
    
    return fig

# ============================================================================
# SIDEBAR - AUDIO INPUT OPTIONS
# ============================================================================

st.sidebar.header("🎤 Audio Input Options")

# Record Voice Option
with st.sidebar.expander("🎙️ Record Voice", expanded=True):
    record_duration = st.slider("Duration (seconds)", 0.5, 5.0, 1.5, 0.1, key="record_dur")
    if not SOUNDDEVICE_AVAILABLE:
        st.warning("⚠️ Audio recording is not available on this platform (e.g., Streamlit Cloud). Please use 'Upload Voice File' or 'Generate Synthetic Voice' instead.")
    else:
        if st.button("🎙️ Record Audio", key="record"):
            try:
                with st.spinner(f"Recording for {record_duration} seconds..."):
                    audio = sd.rec(int(record_duration * st.session_state.sample_rate), 
                                  samplerate=st.session_state.sample_rate, channels=1)
                    sd.wait()
                    st.session_state.audio_data = audio.flatten()
                st.success("✅ Recording completed!")
                st.session_state.auto_analyze = True
                st.rerun()
            except Exception as e:
                st.error(f"Recording failed: {str(e)}")
                st.info("💡 Tip: Check microphone permissions or use 'Upload Voice File' instead")

# Upload Voice Option
with st.sidebar.expander("📁 Upload Voice File", expanded=True):
    uploaded_file = st.file_uploader(
        "Choose an audio file", 
        type=['wav', 'mp3', 'm4a', 'flac', 'ogg'],
        key="upload"
    )
    if uploaded_file is not None:
        try:
            with st.spinner("Loading audio file..."):
                audio_bytes = uploaded_file.read()
                import tempfile
                import os
                with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as tmp_file:
                    tmp_file.write(audio_bytes)
                    tmp_path = tmp_file.name
                
                data, sr = librosa.load(tmp_path, sr=8000)
                st.session_state.audio_data = data
                st.session_state.sample_rate = sr
                os.unlink(tmp_path)
            st.success("✅ Audio file loaded!")
            st.session_state.auto_analyze = True
            st.rerun()
        except Exception as e:
            st.error(f"Upload failed: {str(e)}")

# Generate Voice Option
with st.sidebar.expander("🔊 Generate Synthetic Voice", expanded=True):
    gen_duration = st.slider("Duration (seconds)", 0.5, 3.0, 1.5, 0.1, key="gen_dur")
    gen_pitch = st.slider("Pitch (Hz)", 80, 300, 120, 10, key="gen_pitch")
    if st.button("🔊 Generate Synthetic Speech", key="generate"):
        with st.spinner("Generating synthetic speech..."):
            audio_data, sr = generate_synthetic_speech(duration=gen_duration, sr=8000, pitch=gen_pitch)
            st.session_state.audio_data = audio_data
            st.session_state.sample_rate = sr
        st.success("✅ Synthetic speech generated!")
        st.session_state.auto_analyze = True
        st.rerun()

# Settings
with st.sidebar.expander("⚙️ Settings", expanded=False):
    st.session_state.auto_analyze = st.checkbox("Auto-analyze on load", value=st.session_state.auto_analyze)
    st.session_state.sample_rate = st.selectbox("Sample Rate", [8000, 16000, 22050, 44100], 
                                                index=[8000, 16000, 22050, 44100].index(st.session_state.sample_rate) 
                                                if st.session_state.sample_rate in [8000, 16000, 22050, 44100] else 0)

# Clear audio
if st.sidebar.button("🗑️ Clear Audio", key="clear"):
    st.session_state.audio_data = None
    st.session_state.lpc_coeffs = None
    st.session_state.reconstructed_signal = None
    st.rerun()

# ============================================================================
# MAIN CONTENT AREA
# ============================================================================

if st.session_state.audio_data is not None:
    # Audio Info Dashboard
    st.subheader("📊 Audio Information Dashboard")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Sample Rate", f"{st.session_state.sample_rate} Hz")
    with col2:
        duration = len(st.session_state.audio_data) / st.session_state.sample_rate
        st.metric("Duration", f"{duration:.2f} s")
    with col3:
        st.metric("Samples", f"{len(st.session_state.audio_data):,}")
    with col4:
        max_amp = np.max(np.abs(st.session_state.audio_data))
        st.metric("Max Amplitude", f"{max_amp:.4f}")
    with col5:
        rms = np.sqrt(np.mean(st.session_state.audio_data ** 2))
        st.metric("RMS", f"{rms:.4f}")

    # Audio player
    st.audio(st.session_state.audio_data, sample_rate=st.session_state.sample_rate)

    # Advanced Analysis Parameters
    st.subheader("⚙️ Advanced Analysis Parameters")
    col1, col2, col3 = st.columns(3)
    with col1:
        lpc_order = st.slider("LPC Order", 4, 20, 12, 1)
    with col2:
        frame_size = st.slider("Frame Size", 100, 500, 240, 10)
    with col3:
        show_advanced = st.checkbox("Show Advanced Visualizations", value=True)

    # Perform LPC Analysis
    analyze_button = st.button("🔍 Perform LPC Analysis", key="analyze", use_container_width=True)
    
    if analyze_button or (st.session_state.auto_analyze and st.session_state.lpc_coeffs is None):
        with st.spinner("Performing comprehensive LPC analysis..."):
            try:
                lpc_coeffs, pred_error_gain = lpc_analysis(
                    st.session_state.audio_data, 
                    order=lpc_order, 
                    frame_size=frame_size
                )
                reconstructed_signal = reconstruct_signal(
                    st.session_state.audio_data, 
                    lpc_coeffs, 
                    pred_error_gain
                )
                mse = calculate_mse(st.session_state.audio_data, reconstructed_signal)
                snr = calculate_snr(st.session_state.audio_data, reconstructed_signal)

                st.session_state.lpc_coeffs = lpc_coeffs
                st.session_state.reconstructed_signal = reconstructed_signal
                st.session_state.pred_error_gain = pred_error_gain
                st.session_state.mse = mse
                st.session_state.snr = snr
                st.session_state.auto_analyze = False
                
                st.success("✅ Comprehensive LPC Analysis completed!")
                st.rerun()
            except Exception as e:
                st.error(f"Analysis failed: {str(e)}")

    # Display Results
    if st.session_state.lpc_coeffs is not None:
        # Metrics Dashboard
        st.subheader("📈 Analysis Metrics")
        col1, col2, col3, col4, col5, col6 = st.columns(6)
        with col1:
            st.metric("LPC Order", lpc_order)
        with col2:
            st.metric("MSE", f"{st.session_state.mse:.6e}")
        with col3:
            st.metric("RMSE", f"{np.sqrt(st.session_state.mse):.6f}")
        with col4:
            compression_ratio = (frame_size * 16) / (lpc_order * 32)
            st.metric("Compression", f"{compression_ratio:.1f}:1")
        with col5:
            snr_val = st.session_state.snr if 'snr' in st.session_state else 0
            st.metric("SNR (dB)", f"{snr_val:.2f}" if snr_val != np.inf else "∞")
        with col6:
            bandwidth_reduction = (1 - (lpc_order * 32) / (frame_size * 16)) * 100
            st.metric("Bandwidth ↓", f"{bandwidth_reduction:.1f}%")

        # Advanced Features
        pitch = detect_pitch(st.session_state.audio_data, st.session_state.sample_rate)
        formants = find_formants(st.session_state.lpc_coeffs, st.session_state.sample_rate)
        spectral_features = compute_spectral_features(st.session_state.audio_data, st.session_state.sample_rate)

        # Feature Metrics
        st.subheader("🎵 Audio Features")
        feat_col1, feat_col2, feat_col3, feat_col4, feat_col5 = st.columns(5)
        with feat_col1:
            st.metric("Pitch (Hz)", f"{pitch:.1f}")
        with feat_col2:
            st.metric("Formant 1", f"{formants[0]:.1f} Hz" if len(formants) > 0 else "N/A")
        with feat_col3:
            st.metric("Formant 2", f"{formants[1]:.1f} Hz" if len(formants) > 1 else "N/A")
        with feat_col4:
            st.metric("Spectral Centroid", f"{spectral_features['spectral_centroid']:.1f} Hz")
        with feat_col5:
            st.metric("Zero Crossing Rate", f"{spectral_features['zcr']:.4f}")

        # Visualization Tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Time Domain", "🌊 Frequency Domain", "🎯 Formants & Pitch", "🔍 Advanced", "📥 Export"])

        with tab1:
            st.subheader("Time Domain Analysis")
            fig1 = plt.figure(figsize=(16, 10))
            
            # Original signal
            ax1 = plt.subplot(4, 1, 1)
            samples_to_show = min(2000, len(st.session_state.audio_data))
            ax1.plot(st.session_state.audio_data[:samples_to_show], 
                    color='#3b82f6', linewidth=1.5)
            ax1.set_title('Original Speech Signal', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Sample Index')
            ax1.set_ylabel('Amplitude')
            ax1.grid(True, alpha=0.3)
            ax1.fill_between(range(samples_to_show), st.session_state.audio_data[:samples_to_show], 
                            alpha=0.3, color='#3b82f6')

            # LPC Coefficients
            ax2 = plt.subplot(4, 1, 2)
            colors = ['#3b82f6' if c >= 0 else '#ef4444' for c in st.session_state.lpc_coeffs]
            bars = ax2.bar(range(len(st.session_state.lpc_coeffs)), 
                          st.session_state.lpc_coeffs, color=colors)
            ax2.set_title(f'LPC Coefficients (Order {lpc_order})', 
                         fontsize=14, fontweight='bold')
            ax2.set_xlabel('Coefficient Index')
            ax2.set_ylabel('Coefficient Value')
            ax2.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax2.grid(True, alpha=0.3)
            # Add value labels on bars
            for i, (bar, val) in enumerate(zip(bars, st.session_state.lpc_coeffs)):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{val:.3f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=8)

            # Reconstructed signal
            ax3 = plt.subplot(4, 1, 3)
            samples_to_show = min(2000, len(st.session_state.reconstructed_signal))
            ax3.plot(st.session_state.reconstructed_signal[:samples_to_show], 
                    color='#ef4444', linewidth=1.5)
            ax3.set_title('Reconstructed Signal (LPC)', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Sample Index')
            ax3.set_ylabel('Amplitude')
            ax3.grid(True, alpha=0.3)
            ax3.fill_between(range(samples_to_show), st.session_state.reconstructed_signal[:samples_to_show], 
                            alpha=0.3, color='#ef4444')

            # Comparison
            ax4 = plt.subplot(4, 1, 4)
            samples_to_show = min(2000, len(st.session_state.audio_data))
            ax4.plot(st.session_state.audio_data[:samples_to_show], 
                    color='#3b82f6', linewidth=1.5, label='Original', alpha=0.7)
            ax4.plot(st.session_state.reconstructed_signal[:samples_to_show], 
                    color='#ef4444', linewidth=1.5, label='Reconstructed', 
                    alpha=0.7, linestyle='--')
            ax4.set_title('Original vs Reconstructed Signal Comparison', 
                         fontsize=14, fontweight='bold')
            ax4.set_xlabel('Sample Index')
            ax4.set_ylabel('Amplitude')
            ax4.legend(loc='upper right')
            ax4.grid(True, alpha=0.3)

            plt.tight_layout()
            st.pyplot(fig1)

        with tab2:
            st.subheader("Frequency Domain Analysis")
            fig2 = plt.figure(figsize=(16, 10))
            
            # FFT of Original
            ax1 = plt.subplot(3, 1, 1)
            fft_orig = np.fft.fft(st.session_state.audio_data)
            freqs = np.fft.fftfreq(len(fft_orig), 1/st.session_state.sample_rate)
            magnitude_orig = np.abs(fft_orig)
            positive_freq_idx = freqs >= 0
            ax1.plot(freqs[positive_freq_idx], magnitude_orig[positive_freq_idx], 
                    color='#3b82f6', linewidth=1.5)
            ax1.set_title('Frequency Spectrum - Original Signal', fontsize=14, fontweight='bold')
            ax1.set_xlabel('Frequency (Hz)')
            ax1.set_ylabel('Magnitude')
            ax1.set_xlim(0, st.session_state.sample_rate/2)
            ax1.grid(True, alpha=0.3)
            ax1.fill_between(freqs[positive_freq_idx], magnitude_orig[positive_freq_idx], 
                            alpha=0.3, color='#3b82f6')

            # FFT of Reconstructed
            ax2 = plt.subplot(3, 1, 2)
            fft_recon = np.fft.fft(st.session_state.reconstructed_signal)
            magnitude_recon = np.abs(fft_recon)
            ax2.plot(freqs[positive_freq_idx], magnitude_recon[positive_freq_idx], 
                    color='#ef4444', linewidth=1.5)
            ax2.set_title('Frequency Spectrum - Reconstructed Signal', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Frequency (Hz)')
            ax2.set_ylabel('Magnitude')
            ax2.set_xlim(0, st.session_state.sample_rate/2)
            ax2.grid(True, alpha=0.3)
            ax2.fill_between(freqs[positive_freq_idx], magnitude_recon[positive_freq_idx], 
                            alpha=0.3, color='#ef4444')

            # Spectrogram
            ax3 = plt.subplot(3, 1, 3)
            D_orig = librosa.amplitude_to_db(np.abs(librosa.stft(st.session_state.audio_data)), ref=np.max)
            im_spec = librosa.display.specshow(D_orig, y_axis='hz', x_axis='time', sr=st.session_state.sample_rate, ax=ax3)
            ax3.set_title('Spectrogram - Original Signal', fontsize=14, fontweight='bold')
            plt.colorbar(im_spec, ax=ax3, format='%+2.0f dB')

            plt.tight_layout()
            st.pyplot(fig2)

        with tab3:
            st.subheader("Formant & Pitch Analysis")
            fig3 = plt.figure(figsize=(16, 10))
            
            # Formant visualization
            ax1 = plt.subplot(3, 1, 1)
            if len(formants) > 0:
                formant_freqs = formants[:5]
                formant_heights = [1.0] * len(formant_freqs)
                ax1.stem(formant_freqs, formant_heights, basefmt=" ", linefmt='#10b981', markerfmt='o')
                ax1.set_title('Formant Frequencies', fontsize=14, fontweight='bold')
                ax1.set_xlabel('Frequency (Hz)')
                ax1.set_ylabel('Magnitude')
                ax1.set_xlim(0, 4000)
                ax1.grid(True, alpha=0.3)
                for i, f in enumerate(formant_freqs):
                    ax1.text(f, 1.05, f'F{i+1}\n{f:.1f}Hz', ha='center', fontsize=10, fontweight='bold')

            # Pitch tracking
            ax2 = plt.subplot(3, 1, 2)
            pitches, magnitudes = librosa.piptrack(y=st.session_state.audio_data, sr=st.session_state.sample_rate)
            times = librosa.times_like(pitches, sr=st.session_state.sample_rate)
            pitch_values = []
            for t in range(pitches.shape[1]):
                index = magnitudes[:, t].argmax()
                pitch = pitches[index, t]
                if pitch > 0:
                    pitch_values.append(pitch)
                else:
                    pitch_values.append(np.nan)
            
            ax2.plot(times[:len(pitch_values)], pitch_values, color='#8b5cf6', linewidth=2)
            ax2.axhline(y=pitch, color='r', linestyle='--', label=f'Mean Pitch: {pitch:.1f} Hz')
            ax2.set_title('Pitch Tracking Over Time', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Frequency (Hz)')
            ax2.set_ylim(0, 400)
            ax2.legend()
            ax2.grid(True, alpha=0.3)

            # LPC Filter Frequency Response
            ax3 = plt.subplot(3, 1, 3)
            a = np.concatenate([[1], -st.session_state.lpc_coeffs])
            w, h = signal.freqz(1, a, worN=8000)
            freq_response = np.abs(h)
            freq_hz = w * st.session_state.sample_rate / (2 * np.pi)
            ax3.plot(freq_hz, 20 * np.log10(freq_response), color='#f59e0b', linewidth=2)
            ax3.set_title('LPC Filter Frequency Response', fontsize=14, fontweight='bold')
            ax3.set_xlabel('Frequency (Hz)')
            ax3.set_ylabel('Magnitude (dB)')
            ax3.set_xlim(0, st.session_state.sample_rate/2)
            ax3.grid(True, alpha=0.3)
            # Mark formants
            for i, f in enumerate(formants[:3]):
                if f < st.session_state.sample_rate/2:
                    idx = np.argmin(np.abs(freq_hz - f))
                    ax3.axvline(x=f, color='r', linestyle='--', alpha=0.5)
                    ax3.text(f, 20*np.log10(freq_response[idx]), f'F{i+1}', 
                            ha='center', fontsize=9, color='red')

            plt.tight_layout()
            st.pyplot(fig3)

        with tab4:
            st.subheader("Advanced Visualizations")
            if show_advanced:
                col_adv1, col_adv2 = st.columns(2)
                
                with col_adv1:
                    # Autocorrelation
                    st.write("**Autocorrelation Function**")
                    fig_autocorr = plt.figure(figsize=(8, 5))
                    max_lag = min(200, len(st.session_state.audio_data) // 2)
                    autocorr = autocorrelation(st.session_state.audio_data, max_lag)
                    plt.plot(autocorr, color='#6366f1', linewidth=2)
                    plt.title('Autocorrelation Function', fontsize=12, fontweight='bold')
                    plt.xlabel('Lag')
                    plt.ylabel('Autocorrelation')
                    plt.grid(True, alpha=0.3)
                    st.pyplot(fig_autocorr)

                    # Error signal
                    st.write("**Prediction Error Signal**")
                    fig_error = plt.figure(figsize=(8, 5))
                    error_signal = st.session_state.audio_data - st.session_state.reconstructed_signal
                    samples_to_show = min(1000, len(error_signal))
                    plt.plot(error_signal[:samples_to_show], color='#ec4899', linewidth=1.5)
                    plt.title('Prediction Error (Original - Reconstructed)', fontsize=12, fontweight='bold')
                    plt.xlabel('Sample Index')
                    plt.ylabel('Error')
                    plt.grid(True, alpha=0.3)
                    st.pyplot(fig_error)

                with col_adv2:
                    # Pole-Zero Plot
                    st.write("**Pole-Zero Plot**")
                    fig_pz = plot_pole_zero(st.session_state.lpc_coeffs, st.session_state.sample_rate)
                    st.pyplot(fig_pz)

                    # MFCC Features
                    st.write("**MFCC Features**")
                    fig_mfcc = plt.figure(figsize=(8, 5))
                    ax_mfcc = plt.gca()
                    mfccs = librosa.feature.mfcc(y=st.session_state.audio_data, sr=st.session_state.sample_rate, n_mfcc=13)
                    im = librosa.display.specshow(mfccs, x_axis='time', sr=st.session_state.sample_rate, ax=ax_mfcc)
                    ax_mfcc.set_title('MFCC Features', fontsize=12, fontweight='bold')
                    plt.colorbar(im, ax=ax_mfcc, format='%+2.0f')
                    st.pyplot(fig_mfcc)

        with tab5:
            st.subheader("Export Results")
            
            col_exp1, col_exp2 = st.columns(2)
            
            with col_exp1:
                st.write("**Audio Files**")
                # Download reconstructed audio
                audio_buffer = io.BytesIO()
                audio_normalized = np.int16(
                    st.session_state.reconstructed_signal / 
                    np.max(np.abs(st.session_state.reconstructed_signal)) * 32767
                )
                wavfile.write(audio_buffer, st.session_state.sample_rate, audio_normalized)
                audio_buffer.seek(0)
                
                st.download_button(
                    label="📥 Download Reconstructed Audio (WAV)",
                    data=audio_buffer,
                    file_name="reconstructed_audio.wav",
                    mime="audio/wav",
                    use_container_width=True
                )

                # Download original audio
                audio_buffer_orig = io.BytesIO()
                audio_orig_normalized = np.int16(
                    st.session_state.audio_data / 
                    np.max(np.abs(st.session_state.audio_data)) * 32767
                )
                wavfile.write(audio_buffer_orig, st.session_state.sample_rate, audio_orig_normalized)
                audio_buffer_orig.seek(0)
                
                st.download_button(
                    label="📥 Download Original Audio (WAV)",
                    data=audio_buffer_orig,
                    file_name="original_audio.wav",
                    mime="audio/wav",
                    use_container_width=True
                )

            with col_exp2:
                st.write("**Data Files**")
                # Download LPC coefficients
                coeffs_text = f"LPC Analysis Results\n"
                coeffs_text += f"{'='*50}\n\n"
                coeffs_text += f"LPC Order: {lpc_order}\n"
                coeffs_text += f"Frame Size: {frame_size} samples\n"
                coeffs_text += f"MSE: {st.session_state.mse:.6e}\n"
                coeffs_text += f"RMSE: {np.sqrt(st.session_state.mse):.6f}\n"
                coeffs_text += f"SNR: {st.session_state.snr:.2f} dB\n" if 'snr' in st.session_state else ""
                coeffs_text += f"Prediction Error Gain: {st.session_state.pred_error_gain:.6f}\n"
                coeffs_text += f"Compression Ratio: {compression_ratio:.1f}:1\n"
                coeffs_text += f"Bandwidth Reduction: {bandwidth_reduction:.1f}%\n\n"
                coeffs_text += f"Pitch: {pitch:.1f} Hz\n"
                coeffs_text += f"Formants: {', '.join([f'{f:.1f}' for f in formants[:5]])} Hz\n\n"
                coeffs_text += "LPC Coefficients:\n"
                for i, coeff in enumerate(st.session_state.lpc_coeffs):
                    coeffs_text += f"a[{i+1}] = {coeff:.6f}\n"
                
                st.download_button(
                    label="📥 Download LPC Coefficients (TXT)",
                    data=coeffs_text,
                    file_name="lpc_coefficients.txt",
                    mime="text/plain",
                    use_container_width=True
                )

                # Download analysis report
                report_text = f"""
LPC SPEECH ANALYSIS REPORT
{'='*60}

AUDIO INFORMATION
-----------------
Sample Rate: {st.session_state.sample_rate} Hz
Duration: {duration:.2f} seconds
Total Samples: {len(st.session_state.audio_data):,}
Max Amplitude: {max_amp:.4f}
RMS: {rms:.4f}

LPC ANALYSIS PARAMETERS
-----------------------
LPC Order: {lpc_order}
Frame Size: {frame_size} samples ({frame_size/st.session_state.sample_rate*1000:.1f} ms)

ANALYSIS RESULTS
----------------
Mean Squared Error (MSE): {st.session_state.mse:.6e}
Root Mean Squared Error (RMSE): {np.sqrt(st.session_state.mse):.6f}
Signal-to-Noise Ratio (SNR): {st.session_state.snr:.2f} dB
Prediction Error Gain: {st.session_state.pred_error_gain:.6f}
Compression Ratio: {compression_ratio:.1f}:1
Bandwidth Reduction: {bandwidth_reduction:.1f}%

AUDIO FEATURES
--------------
Pitch: {pitch:.1f} Hz
Formant 1: {formants[0]:.1f} Hz
Formant 2: {formants[1]:.1f} Hz
Formant 3: {formants[2]:.1f} Hz
Spectral Centroid: {spectral_features['spectral_centroid']:.1f} Hz
Spectral Rolloff: {spectral_features['spectral_rolloff']:.1f} Hz
Zero Crossing Rate: {spectral_features['zcr']:.4f}

LPC COEFFICIENTS
----------------
"""
                for i, coeff in enumerate(st.session_state.lpc_coeffs):
                    report_text += f"a[{i+1}] = {coeff:.6f}\n"

                st.download_button(
                    label="📥 Download Full Report (TXT)",
                    data=report_text,
                    file_name="lpc_analysis_report.txt",
                    mime="text/plain",
                    use_container_width=True
                )

        # Reconstructed audio player
        st.subheader("🔊 Audio Playback")
        col_play1, col_play2 = st.columns(2)
        with col_play1:
            st.write("**Original Audio**")
            st.audio(st.session_state.audio_data, sample_rate=st.session_state.sample_rate)
        with col_play2:
            st.write("**Reconstructed Audio**")
            st.audio(st.session_state.reconstructed_signal, 
                    sample_rate=st.session_state.sample_rate)

        # Comprehensive Analysis Summary
        with st.expander("📋 Detailed Analysis Summary", expanded=False):
            st.markdown(f"""
            ### LPC Analysis Results
            
            **Compression Performance:**
            - Compression Ratio: {compression_ratio:.1f}:1
            - Bandwidth Reduction: {bandwidth_reduction:.1f}%
            - Bits per Frame (Original): {frame_size * 16} bits
            - Bits per Frame (LPC): {lpc_order * 32} bits
            
            **Quality Metrics:**
            - Mean Squared Error (MSE): {st.session_state.mse:.6e}
            - Root Mean Squared Error (RMSE): {np.sqrt(st.session_state.mse):.6f}
            - Signal-to-Noise Ratio (SNR): {st.session_state.snr:.2f} dB
            - Prediction Error Gain: {st.session_state.pred_error_gain:.6f}
            
            **Audio Characteristics:**
            - Fundamental Frequency (Pitch): {pitch:.1f} Hz
            - Formant Frequencies: {', '.join([f'F{i+1}={f:.1f}Hz' for i, f in enumerate(formants[:5])])}
            - Spectral Centroid: {spectral_features['spectral_centroid']:.1f} Hz
            - Zero Crossing Rate: {spectral_features['zcr']:.4f}
            
            **Interpretation:**
            - LPC reconstruction is **lossy** (MSE > 0), which is expected for compression
            - The model successfully captures vocal tract characteristics (formants)
            - Formant frequencies indicate vowel-like sounds in the speech signal
            - High compression ratio makes it suitable for low-bandwidth communication
            - SNR value indicates the quality of reconstruction relative to the original signal
            """)

else:
    # Welcome message
    st.info("👈 **Welcome!** Use the sidebar to record, upload, or generate audio to begin advanced LPC analysis.")
    
    col_welcome1, col_welcome2 = st.columns(2)
    
    with col_welcome1:
        st.markdown("""
        ### 🎯 Key Features:
        
        **Audio Input:**
        - 🎙️ **Record Voice** - Direct microphone recording
        - 📁 **Upload Files** - Support for WAV, MP3, M4A, FLAC, OGG
        - 🔊 **Generate Synthetic** - Create test signals with customizable pitch
        
        **Advanced Analysis:**
        - 📊 **Time Domain** - Waveform visualization and comparison
        - 🌊 **Frequency Domain** - FFT, spectrograms, spectral analysis
        - 🎯 **Formant Detection** - Automatic formant frequency extraction
        - 🎵 **Pitch Tracking** - Fundamental frequency analysis
        - 🔍 **Advanced Visualizations** - Pole-zero plots, autocorrelation, MFCC
        
        **Export Options:**
        - 📥 Download reconstructed audio
        - 📥 Export LPC coefficients
        - 📥 Generate comprehensive reports
        """)
    
    with col_welcome2:
        st.markdown("""
        ### 📚 About LPC Analysis:
        
        **Linear Predictive Coding (LPC)** is a powerful method for:
        
        - **Speech Compression** - Achieve 10:1 compression ratios
        - **Feature Extraction** - Extract vocal tract characteristics
        - **Speech Recognition** - Model-based speech analysis
        - **Voice Synthesis** - Reconstruct speech from parameters
        
        **Applications:**
        - GSM cellular communication (13 kbps)
        - MELP vocoder (military, 2.4 kbps)
        - Satellite communications
        - Voice assistants and speech recognition
        
        **How It Works:**
        1. Models vocal tract as an all-pole filter
        2. Extracts LPC coefficients via Levinson-Durbin recursion
        3. Represents speech with fewer parameters
        4. Enables efficient compression and analysis
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p style='font-size: 0.9rem;'>🎤 Advanced LPC Speech Analysis Tool | Created with Streamlit</p>
    <p style='font-size: 0.8rem; margin-top: 0.5rem;'>Features: Real-time Analysis • Frequency Domain • Formant Detection • Pitch Tracking • Advanced Visualizations</p>
</div>
""", unsafe_allow_html=True)
