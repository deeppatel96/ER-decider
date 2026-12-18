#!/usr/bin/env bash
# Download datasets into data/raw/.
#
#   scripts/download_data.sh demo      # open-access MIMIC-IV + MIMIC-IV-ED demos (no login)
#   scripts/download_data.sh mcmed     # MC-MED v1.0.1 tables (credentialed; prompts for PhysioNet login)
#
# MC-MED: only the CSV tables are fetched. The waveforms/ folder (WFDB) is skipped:
# it is very large and not used by this project.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW"

fetch_zip () {  # $1 = physionet project slug, $2 = output dir name, $3 = version
  local slug="$1" out="$RAW/$2" ver="${3:-2.2}"
  if [ -d "$out" ] && [ -n "$(ls -A "$out")" ]; then echo "[skip] $out exists"; return; fi
  mkdir -p "$out"
  echo "[get] $slug $ver"
  curl -fL --retry 3 -o "$out.zip" "https://physionet.org/content/$slug/get-zip/$ver/"
  unzip -q "$out.zip" -d "$out" && rm "$out.zip"
}

download_demo () {   # all open access (ODbL), no login
  fetch_zip mimic-iv-demo    mimic-iv-demo
  fetch_zip mimic-iv-ed-demo mimic-iv-ed-demo
  fetch_zip eicu-crd-demo    eicu-crd-demo  2.0.1
}

download_mcmed () {
  local out="$RAW/mc-med" base="https://physionet.org/files/mc-med/1.0.1"
  mkdir -p "$out"
  read -rp "PhysioNet username: " PN_USER
  # curl prompts for the password itself, so it never lands in shell history.
  for f in visits.csv labs.csv numerics.csv orders.csv pmh.csv meds.csv rads.csv \
           split_random_train.csv split_random_val.csv split_random_test.csv \
           split_chrono_train.csv split_chrono_val.csv split_chrono_test.csv \
           LICENSE.txt SHA256SUMS.txt; do
    if [ -s "$out/$f" ]; then echo "[skip] $f"; continue; fi
    echo "[get] $f"
    curl -fL --retry 3 -C - -u "$PN_USER" -o "$out/$f" "$base/$f"
  done
  (cd "$out" && grep -E ' (visits|labs|numerics|orders|pmh|meds|rads|split_[a-z_]+)\.csv$' SHA256SUMS.txt \
     | sed -E 's/^([0-9a-f]{64}) /\1  /' | shasum -a 256 -c -)|| echo "WARNING: checksum mismatch — re-download the failing file(s)."
}

case "${1:-demo}" in
  demo)  download_demo ;;
  mcmed) download_mcmed ;;
  all)   download_demo; download_mcmed ;;
  *) echo "usage: $0 [demo|mcmed|all]"; exit 1 ;;
esac
