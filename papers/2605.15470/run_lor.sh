#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mode=${1:-pilot}
case "$mode" in
  pilot|full|all) ;;
  *) echo "Usage: bash run_lor.sh [pilot|full|all]" >&2; exit 2 ;;
esac

if [[ "$mode" == full ]] && { [[ ! -s outputs/pilot-1/class4_temperature.csv ]] || [[ ! -s outputs/pilot-2/class4_temperature.csv ]]; }; then
  echo "Run the one-week and two-week validation first with: bash run_lor.sh pilot" >&2
  exit 2
fi

mkdir -p logs
exec > >(tee -a "logs/lor-${mode}.log") 2>&1
date -u
free -h
df -h .
/bin/echo "Verifying the pinned OceanBench source archive."
printf '%s  %s\n' '768701d1451d53354416454cce8c1705ad83cca8b00f44dcc0b8e13d098c6837' \
  'oceanbench-db2b572049502766a422abc5ea3c20c56563bce4.zip' | sha256sum -c -
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.13.14 .venv
fi
uv pip install --python .venv/bin/python -r requirements-lor.txt ./oceanbench-db2b572049502766a422abc5ea3c20c56563bce4.zip
uv pip check --python .venv/bin/python
.venv/bin/python --version

forecast_revision=e8a6ec77f99d413f2648df6041cd4682904e45b2
metadata_patterns=(--include "njord_forecasts.zarr/.*" --include "njord_forecasts.zarr/thetao/.*")
for coordinate in depth first_day_datetime latitude longitude lead_day_index; do
  metadata_patterns+=(--include "njord_forecasts.zarr/$coordinate/**")
done

download_temperature() {
  .venv/bin/hf download deinal/njord-forecasts --type dataset --revision "$forecast_revision" \
    --local-dir data --max-workers 4 "${metadata_patterns[@]}" --include "$1"
}

if [[ "$mode" == pilot || "$mode" == all ]]; then
  .venv/bin/python -B -u verify_class4_batching.py
  download_temperature "njord_forecasts.zarr/thetao/[01].0.*"
  .venv/bin/python -B -u run_class4_batched.py --weeks 1 --output outputs/pilot-1 \
    --expected reference/class4_temperature.csv
  .venv/bin/python -B -u run_class4_batched.py --weeks 2 --output outputs/pilot-2 --check-reference
fi

if [[ "$mode" == full || "$mode" == all ]]; then
  download_temperature "njord_forecasts.zarr/thetao/**"
  .venv/bin/python -B -u run_class4_batched.py --weeks 52 --output outputs/full
fi
