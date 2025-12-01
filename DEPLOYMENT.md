# Streamlit Cloud Deployment Guide

## Prerequisites

1. GitHub account
2. Streamlit Cloud account (free at https://streamlit.io/cloud)
3. Your code pushed to a GitHub repository

## Deployment Steps

### 1. Push to GitHub
```bash
git add .
git commit -m "Prepare for Streamlit Cloud deployment"
git push origin main
```

### 2. Deploy on Streamlit Cloud

1. Go to https://share.streamlit.io/
2. Click "New app"
3. Connect your GitHub account (if not already connected)
4. Select your repository: `SPR-Cia-3`
5. Select branch: `main`
6. Main file path: `streamlit_app.py`
7. Click "Deploy"

### 3. Configuration

The app is pre-configured with:
- ✅ `.streamlit/config.toml` - Theme and server settings
- ✅ `requirements.txt` - All Python dependencies
- ✅ Cloud-compatible code (handles missing sounddevice gracefully)

## Features Available on Streamlit Cloud

✅ **Upload Voice File** - Fully functional  
✅ **Generate Synthetic Voice** - Fully functional  
✅ **LPC Analysis** - Fully functional  
✅ **All Visualizations** - Fully functional  
✅ **Export Features** - Fully functional  

⚠️ **Record Voice** - Not available (requires microphone access, which Streamlit Cloud doesn't support)

## Notes

- The app will automatically detect if it's running on Streamlit Cloud
- Recording feature will show a helpful message instead of crashing
- All other features work perfectly on the cloud
- The app will automatically install dependencies from `requirements.txt`

## Troubleshooting

If deployment fails:
1. Check that `streamlit_app.py` is in the root directory
2. Verify `requirements.txt` has all dependencies
3. Check Streamlit Cloud logs for specific errors
4. Ensure all file paths are relative (not absolute)

## Local Development

For local development with recording capability:
```bash
pip install sounddevice
```

This is optional and not required for Streamlit Cloud deployment.

