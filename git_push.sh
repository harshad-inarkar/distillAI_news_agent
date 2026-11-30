#!/usr/bin/env bash
set -euo pipefail

IGNORE_SANITY=false
COMMIT_MSG="distillAI: latest changes"
BRANCH="main"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --ignore-sanity)
            IGNORE_SANITY=true
            shift
            ;;
        -m|--message)
            if [[ -z "${2:-}" ]]; then
                echo "Error: $1 requires a commit message."
                exit 1
            fi
            COMMIT_MSG="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--ignore-sanity] [-m \"commit message\"]"
            exit 1
            ;;
    esac
done

if [[ "$IGNORE_SANITY" == false ]]; then
    echo "=== Running project sanity checks ==="
    if ! ./project_sanity.sh; then
        echo "❌ Sanity check failed. Aborting commit and push."
        echo "   Re-run with --ignore-sanity to bypass."
        exit 1
    fi
else
    echo "⚠️  Skipping sanity checks (--ignore-sanity)."
fi

echo "=== Staging changes ==="
git add -A .

if git diff --cached --quiet; then
    echo "ℹ️  No changes to commit."
    exit 0
fi

echo "=== Committing & pushing to origin/${BRANCH} ==="
git commit -m "$COMMIT_MSG"
git push origin "$BRANCH"
echo "✅ Pushed successfully."