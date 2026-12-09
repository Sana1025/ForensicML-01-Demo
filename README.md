# ForensicML-01

A sample-only visual speech research dashboard. The app runs a released
CNN + BiLSTM checkpoint on three approved held-out GRID recordings and shows
mouth extraction, CTC decoding evidence and the calibration decision.

The measured speaker-independent pilot achieved 89.0% CER, 100% WER,
0% exact sentence match and 0% prediction coverage on 24 S04 test clips.
The checkpoint retains its validation calibration. The pilot is unsuitable
as verified forensic evidence.

See [DATA_LICENSE.md](DATA_LICENSE.md) for the recordings, alignment text,
and detector license. The videos are distributed as silent adaptations.

Deploy `streamlit_app.py` from `main` on Streamlit Community Cloud using Python 3.11. For local use, install the requirements and run `python -m streamlit run streamlit_app.py`.
