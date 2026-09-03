#!/bin/bash
# Launch a lite-benchmarks run through the local dashboard on port 8000.
# Sets HF_HOME/TMP/TEMP inside the project so sandboxed children can write.
set -e
ROOT='C:\Users\lavvo\Documents\lite-benchmarks'
powershell -NoProfile -Command "\$env:HF_HOME='C:\Users\lavvo\Documents\lite-benchmarks\.hf_cache'; \$env:TMP='C:\Users\lavvo\Documents\lite-benchmarks\.tmp'; \$env:TEMP='C:\Users\lavvo\Documents\lite-benchmarks\.tmp'; Start-Process -FilePath 'C:\Users\lavvo\Documents\lite-benchmarks\.venv\Scripts\python.exe' -ArgumentList 'web_app.py','--no-browser' -WorkingDirectory 'C:\Users\lavvo\Documents\lite-benchmarks' -WindowStyle Hidden"
sleep 4
curl -s --max-time 5 http://localhost:8000/api/status | head -c 120
