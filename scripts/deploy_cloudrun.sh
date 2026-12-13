#!/usr/bin/env bash
# Publish Noise to Reason to Google Cloud Run (read-only public mode, CPU only).
#
#   brew install --cask gcloud-cli
#   gcloud auth login
#   scripts/deploy_cloudrun.sh YOUR-PROJECT-ID          # optional 2nd arg: region (default us-central1)
#
# Cloud Build builds the Dockerfile from this folder, and Cloud Run serves it at a *.run.app address.
# The service scales to zero when idle (free), and --max-instances 1 caps how much it can ever run at once.
set -euo pipefail
PROJECT="${1:?usage: scripts/deploy_cloudrun.sh PROJECT-ID [REGION]}"
REGION="${2:-us-central1}"   # us-central1, us-east1 and us-west1 are in the free tier's region list
SERVICE=llm-atlas   # the original name; kept because noisetoreason.com is mapped to this service
cd "$(dirname "$0")/.."

# Search engines read the pre-rendered text of each page (web/prerender.json). Rebuild it so it matches the chapters.
node scripts/prerender.mjs >/dev/null
git diff --quiet -- web/prerender.json || echo "note: web/prerender.json changed; commit it after this deploy."

gcloud config set project "$PROJECT" >/dev/null
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com

gcloud run deploy "$SERVICE" \
  --source . \
  --region "$REGION" \
  --allow-unauthenticated \
  --port 7860 \
  --cpu 1 --memory 1Gi \
  --min-instances 0 --max-instances 1 \
  --concurrency 20 --timeout 60 \
  --update-env-vars ATLAS_PUBLIC=1   # update, not set: keeps settings added later (ATLAS_SOURCE_URL, …)

echo
gcloud run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)'
