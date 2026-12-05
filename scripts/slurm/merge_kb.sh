#!/bin/bash
# Merge the per-task meta-KBs written by the array into the shared meta-KB, so
# the next batch warm-starts from everything the batch learned (the array reads
# the shared KB via `atom run --kb-shared`). Records are versioned append-only
# JSONL, so a de-duplicated concatenation is a safe merge — and re-running this
# script never duplicates records.
#
# Chain after the array:
#   JID=$(sbatch --parsable --array=1-N%16 scripts/slurm/atom_array.sbatch)
#   sbatch --dependency=afterany:$JID scripts/slurm/merge_kb.sh
#SBATCH --job-name=atom-kb-merge
#SBATCH --output=logs/kb_merge_%j.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:05:00
set -euo pipefail

KBROOT=${KBROOT:-$HOME/atom/kb-array}
SHARED=${SHARED:-${ATOM_HOME:-$HOME/atom/home}/metakb}
mkdir -p "$SHARED"
touch "$SHARED/records.jsonl"

before=$(wc -l < "$SHARED/records.jsonl" | tr -d ' ')
tmp=$(mktemp "$SHARED/records.jsonl.XXXXXX")
# shared first (keeps its order), then every task file; drop exact duplicates
cat "$SHARED/records.jsonl" "$KBROOT"/task-*/records.jsonl 2>/dev/null \
    | awk 'NF && !seen[$0]++' > "$tmp" || true
mv "$tmp" "$SHARED/records.jsonl"
after=$(wc -l < "$SHARED/records.jsonl" | tr -d ' ')
echo "merged $((after - before)) new record(s) into $SHARED/records.jsonl ($after total)"
