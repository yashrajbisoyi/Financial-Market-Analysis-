# Financial Market Analysis Web App

This project is a local Streamlit dashboard for:

- stock trend analysis
- rolling volatility tracking
- news sentiment scoring
- correlation heatmap visualization

## Run locally

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start the app:

```bash
python -m streamlit run app.py
```

If port `8501` is already in use, run:

```bash
python -m streamlit run app.py --server.port 8502
```

## Notes

- Use `python -m streamlit` instead of `streamlit` if the CLI is not available on your PATH.
- The dashboard currently uses deterministic sample market data so it runs reliably in a local environment without external API setup.
