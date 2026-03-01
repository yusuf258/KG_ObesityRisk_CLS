@echo off
chcp 65001 > nul
echo Starting 17_ObesityRisk_CLS on port 8517...
cd /d "C:\Users\Yusuf\Veri Bilimi Projeleri\Homework\KagglePro_v2\17_ObesityRisk_CLS"
streamlit run streamlit_app.py --server.port=8517 --server.headless false
pause
