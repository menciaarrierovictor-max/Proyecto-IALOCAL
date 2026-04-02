@echo off
cd /d "C:\Users\Victor\Desktop\PROYECTO\local-ai-assistant"

netstat -ano | findstr :8000 > nul
if %errorlevel%==0 (
    exit /b 0
)

start "" "C:\Users\Victor\Desktop\PROYECTO\local-ai-assistant\dist\LocalAssistantAPI.exe"
exit /b 0