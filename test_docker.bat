@echo off

docker compose up -d --build
if %ERRORLEVEL% neq 0 goto :fail

timeout /t 3 /nobreak > nul

curl.exe -f -s http://localhost:8000/ > nul
if %ERRORLEVEL% neq 0 goto :fail

curl.exe -f -s http://localhost:8000/health > nul
if %ERRORLEVEL% neq 0 goto :fail

echo [OK] Docker smoke test passed!
docker compose down
exit /b 0

:fail
echo [ERROR] Docker smoke test failed!
docker compose down
exit /b 1