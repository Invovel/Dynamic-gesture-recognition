# Local build only. No hardware writes.
param([string]$base='D:\.espressif\v6.1', [switch]$SplitOnly)
$ErrorActionPreference='Stop'
Set-Location (Split-Path (Split-Path $PSScriptRoot))
$split='ON'
if (!$SplitOnly) {
    $split='OFF'
    & '.\build\teacher\Scripts\python.exe' -m pc.bench_export
    if ($LASTEXITCODE) {throw "Model export failed"}
}
$env:IDF_PATH="$base\esp-idf"
$env:IDF_TOOLS_PATH="$base\tools"
$env:IDF_PYTHON_ENV_PATH="$base\tools\python\v6.1\venv"
$env:IDF_COMPONENT_MANAGER='0'
$env:IDF_TOOLCHAIN='clang'
$env:ESP_ROM_ELF_DIR="$base\tools\esp-rom-elfs\20241011"
$env:ESP_CLANG_LIBS="$base\tools\esp-clang-libs\esp-21.1.3_20260408\esp-clang"
$env:Path="$env:IDF_PYTHON_ENV_PATH\Scripts;$base\tools\ninja\1.12.1;$base\tools\cmake\4.0.3\bin;$base\tools\esp-clang\esp-21.1.3_20260408\esp-clang\bin;$base\tools\xtensa-esp-elf\esp-15.2.0_20251204\xtensa-esp-elf\bin;$base\tools\esp32ulp-elf\2.38_20240113\esp32ulp-elf\bin;$env:Path"
& "$env:IDF_PYTHON_ENV_PATH\Scripts\python.exe" "$env:IDF_PATH\tools\idf.py" -C esp32/camera_bench -B "$PWD\build\camera_bench_current" -D "SDKCONFIG=$PWD/build/current_bench_sdkconfig" -D IDF_TARGET=esp32s3 -D IDF_TOOLCHAIN=clang -D "SPLIT_ONLY=$split" build *> build/current-bench-build.log
$code=$LASTEXITCODE
Get-Content build/current-bench-build.log -Tail 14
if ($code) {throw "ESP-IDF build failed"}
