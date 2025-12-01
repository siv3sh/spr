# LPC Speech Analysis - Streamlit Application

This project contains a comprehensive Linear Predictive Coding (LPC) speech analysis tool with both a Jupyter notebook and an interactive Streamlit web application.

## 📁 Files

- `SPR_cia3.ipynb` - Original Jupyter notebook with LPC analysis
- `SPR_cia3.pdf` - PDF document generated from the notebook
- `streamlit_app.py` - Interactive Streamlit web application
- `requirements.txt` - Python dependencies

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Note for macOS users:** You may need to install PortAudio for sounddevice:
```bash
brew install portaudio
```

### 2. Run Streamlit App

```bash
streamlit run streamlit_app.py
```

The app will open in your default web browser at `http://localhost:8501`

## 🎤 Features

### Audio Input Options

1. **Record Voice** 🎙️
   - Record audio directly from your microphone
   - Adjustable recording duration (0.5-5 seconds)
   - Real-time recording with visual feedback

2. **Upload Voice File** 📁
   - Support for multiple audio formats:
     - WAV, MP3, M4A, FLAC, OGG
   - Automatic resampling to 8 kHz

3. **Generate Synthetic Speech** 🔊
   - Create synthetic speech signals for testing
   - Adjustable duration (0.5-3 seconds)
   - Includes formant-like resonances and harmonics

### Analysis Features

- **Live Graphs** 📈
  - Original signal waveform
  - LPC coefficients visualization
  - Reconstructed signal waveform
  - Side-by-side comparison

- **Interactive Parameters** ⚙️
  - Adjustable LPC order (4-20)
  - Adjustable frame size (100-500 samples)

- **Metrics Display** 📊
  - Mean Squared Error (MSE)
  - Root Mean Squared Error (RMSE)
  - Compression ratio
  - Bandwidth reduction percentage

- **Audio Playback** 🔊
  - Play original audio
  - Play reconstructed audio
  - Compare audio quality

- **Export Options** 💾
  - Download reconstructed audio (WAV format)
  - Download LPC coefficients (TXT format)

## 📊 LPC Analysis Overview

Linear Predictive Coding (LPC) is a method used to:

- **Model speech signals** by representing the vocal tract as an all-pole filter
- **Compress speech** for low-bandwidth communication
- **Extract features** for speech recognition
- **Synthesize speech** from parameters

### Key Concepts

- **LPC Order**: Number of coefficients used (typically 10-16)
- **Frame Size**: Analysis window size (typically 20-30 ms)
- **Compression Ratio**: Ratio of original to compressed data
- **MSE**: Measure of reconstruction quality

## 🔧 Technical Details

### LPC Algorithm

1. **Autocorrelation**: Compute autocorrelation function of windowed signal
2. **Levinson-Durbin**: Solve for LPC coefficients recursively
3. **Reconstruction**: Reconstruct signal using coefficients and prediction error
4. **Evaluation**: Calculate MSE between original and reconstructed signals

### Applications

- GSM cellular communication (13 kbps)
- MELP vocoder (military, 2.4 kbps)
- Satellite communications
- Speech recognition systems
- Voice synthesis

## 📝 Usage Tips

1. **For best results:**
   - Use clear, noise-free recordings
   - Record for at least 1 second
   - Speak clearly into the microphone

2. **Parameter tuning:**
   - Higher LPC order = better quality but more parameters
   - Frame size should match speech characteristics
   - Typical values: Order=12, Frame Size=240 samples

3. **Troubleshooting:**
   - If recording fails, check microphone permissions
   - Ensure audio files are in supported formats
   - Use synthetic generation for testing if hardware issues occur

## 🐛 Troubleshooting

### Recording Issues

- **macOS**: Grant microphone permissions in System Preferences
- **Linux**: Install `portaudio19-dev`: `sudo apt-get install portaudio19-dev`
- **Windows**: Ensure microphone drivers are installed

### Audio Loading Issues

- Ensure audio files are not corrupted
- Try converting to WAV format first
- Check file size (very large files may cause issues)

## 📚 References

- LPC analysis for speech compression
- Levinson-Durbin recursion algorithm
- Speech signal processing fundamentals

## 📄 License

This project is for educational purposes.

---

**Created with Streamlit** 🎈

