$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$env:PYTHONPATH = "src"

python -B -m tch_forecast.cli daily-update `
  --use-starrocks `
  --output outputs `
  --horizon-days 30 `
  --model-type cluster_ml `
  --min-qty 1 `
  --min-gross-sales 1000 `
  --min-order-count 0.5

