# Run with the desired Python environment active.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (!$env:ACADOS_SOURCE_DIR -or !$env:MINGW_BIN) {
        throw 'Set ACADOS_SOURCE_DIR and MINGW_BIN first. See docs/setup.md.'
    }
    $env:ACADOS_SOURCE_DIR = (Resolve-Path -LiteralPath $env:ACADOS_SOURCE_DIR).Path
    $env:MINGW_BIN = (Resolve-Path -LiteralPath $env:MINGW_BIN).Path
    foreach ($item in 'bin/acados.dll','bin/hpipm.dll','bin/blasfeo.dll','bin/t_renderer.exe',
                      'lib/acados.lib','lib/hpipm.lib','lib/blasfeo.lib','interfaces/acados_template') {
        $file = Join-Path $env:ACADOS_SOURCE_DIR $item
        if (!(Test-Path -LiteralPath $file)) { throw "Missing $file" }
    }
    python -B src/generate.py
    if ($LASTEXITCODE) { throw 'Solver generation failed' }
    python -B src/build_native.py
    if ($LASTEXITCODE) { throw 'KF build failed' }
} finally {
    Pop-Location
}
