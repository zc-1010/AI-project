#!/bin/bash
# Double-click this file (in Finder) to start the demo; it opens in your browser.
# Close this Terminal window (or press Ctrl+C in it) to stop the demo.
cd "$(dirname "$0")"
source .venv/bin/activate
streamlit run code/app.py --browser.gatherUsageStats false
