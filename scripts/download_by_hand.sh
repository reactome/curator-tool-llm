#!/usr/bin/env bash
# Download by hand the papers a spreadsheet run could not fetch (its pdf_to_download.tsv): opens their pages in the
# browser 10 at a time, and moves each PDF you download into the PDF folder under the name the run looks for.
#
#   scripts/download_by_hand.sh tier12/pdf_to_download.tsv --pdf-dir pdf
#
# `--help` lists every option. Environment (optional): CONDA_ENV (default reactome_ai).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV="${CONDA_ENV:-reactome_ai}"

if ! python -c 'import pymupdf' 2>/dev/null; then
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$CONDA_ENV"
  fi
  python -c 'import pymupdf' 2>/dev/null || {
    echo "PyMuPDF was not found. Activate your environment or set CONDA_ENV." >&2; exit 1; }
fi

exec env PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}" python -m curator_llm.download_helper "$@"
