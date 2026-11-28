# Builds. Tests run only when asked:
#   -Test   every test
#   -Fast   the fast tests only (ctest -LE slow), for iteration inside a task
param([switch]$Test, [switch]$Fast)

$ErrorActionPreference = 'Stop'

$compiler = 'C:\msys64\mingw64\bin\g++.exe'
if (-not (Test-Path -LiteralPath $compiler)) {
    $found = Get-Command g++ -ErrorAction SilentlyContinue
    if (-not $found) { throw 'g++ was not found' }
    $compiler = $found.Source
}

$cmake = Get-Command cmake -ErrorAction SilentlyContinue
if ($cmake) {
    $cmake = $cmake.Source
} else {
    $cmake = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
    if (-not (Test-Path -LiteralPath $cmake)) { throw 'cmake was not found' }
}

$ninja = Get-Command ninja -ErrorAction SilentlyContinue
if ($ninja) {
    $ninja = $ninja.Source
} else {
    $ninja = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe'
    if (-not (Test-Path -LiteralPath $ninja)) { throw 'ninja was not found' }
}

$env:PATH = "$(Split-Path -Parent $compiler);$(Split-Path -Parent $ninja);$env:PATH"
New-Item -ItemType Directory -Force -Path build | Out-Null
$env:TEMP = (Resolve-Path -LiteralPath build).Path
$env:TMP = $env:TEMP
$compilerCmake = $compiler -replace '\\', '/'
$ninjaCmake = $ninja -replace '\\', '/'

& $cmake -S . -B build -G Ninja "-DNANOSM_WERROR=ON" "-DCMAKE_MAKE_PROGRAM=$ninjaCmake" "-DCMAKE_CXX_COMPILER=$compilerCmake"
if ($LASTEXITCODE -ne 0) { throw 'cmake configure failed' }

& $cmake --build build
if ($LASTEXITCODE -ne 0) { throw 'cmake build failed' }

if (-not ($Test -or $Fast)) { return }

# Every unit test is its own ctest entry, so the run spreads over the cores.
$ctest = Join-Path (Split-Path -Parent $cmake) 'ctest.exe'
$ctestArgs = @('--test-dir', 'build', '-j', [Environment]::ProcessorCount, '--output-on-failure')
if ($Fast) { $ctestArgs += @('-LE', 'slow') }
& $ctest @ctestArgs
if ($LASTEXITCODE -ne 0) { throw 'tests failed' }
