#!/usr/bin/env bash
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

python3 "$REPO_ROOT/vina_kb_screen.py" \
  --receptor "$SCRIPT_DIR/receptor.pdb" \
  --ligands "$SCRIPT_DIR/ligands.smi" \
  --ref_ligand "$SCRIPT_DIR/ref_ligand.sdf" \
  --mode best \
  --out "$SCRIPT_DIR/out_demo" \
  --workers 2 --cpu 2
