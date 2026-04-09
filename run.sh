#!/bin/bash
cd "$(dirname "$0")"
python3 -m streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true \
  --browser.gatherUsageStats false \
  --logger.level info
