# Troubleshooting

| What you see | Why | What to do |
|---|---|---|
| `numpy.core.multiarray failed to import` or `OpenCV could not start` | OpenCV is too old for your NumPy | `python -m pip install --upgrade "opencv-python-headless>=4.10"` |
| `No trained model yet` | The model files are missing | Train the model, or put `model.keras`, `report.json` and `samples.npz` next to `neuroscan_lab.py` |
| `Folder not found: path/to/dataset` | The example path was not replaced | Use the real location of your dataset |
| `must contain the folders Training and Testing` | The path points to the wrong level | Choose the folder that directly contains both |
| `streamlit` is not recognised | It is not on your PATH | `python -m streamlit run neuroscan_lab.py` |
| Streamlit asks for an email | Optional newsletter | Press Enter |
| Colab says GPU: none | The runtime has no GPU | Runtime → Change runtime type → GPU |
| Training is very slow on Windows | Current TensorFlow does not use the GPU directly on Windows | Train on Colab, then run the app on your PC |
| Browser does not open | | Go to http://localhost:8501 |

## Use a separate environment

This keeps the project's packages away from your other work. On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run neuroscan_lab.py
```

On macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run neuroscan_lab.py
```
