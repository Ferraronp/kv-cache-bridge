@echo off
setlocal
pushd "%~dp0" || exit /b 1

if not defined KV_BRIDGE_PORT set "KV_BRIDGE_PORT=9000"
set "IMAGE=kv-cache-bridge-colab:sm86-sm89"

docker info >nul 2>&1
if errorlevel 1 (
    echo Start Docker Desktop with the WSL 2 Linux container backend.
    goto :failed
)
if not exist "runs\" (
    mkdir "runs"
    if errorlevel 1 goto :failed
)
if not exist "models\" (
    mkdir "models"
    if errorlevel 1 goto :failed
)

docker build --platform linux/amd64 --tag "%IMAGE%" .
if errorlevel 1 goto :failed

echo Connect Colab to the local runtime using the token URL printed below.
docker run --rm --init --gpus all --shm-size=2g -p "127.0.0.1:%KV_BRIDGE_PORT%:8080" ^
    --mount "type=volume,source=kv-cache-bridge-sm8x,target=/var/lib/kv-cache-bridge" ^
    --mount "type=bind,source=%CD%\runs,target=/var/lib/kv-cache-bridge/runs" ^
    --mount "type=bind,source=%CD%\models,target=/models,readonly" "%IMAGE%"
if errorlevel 1 goto :failed

popd
exit /b 0

:failed
echo Launch failed. See the Docker output above.
popd
pause
exit /b 1
