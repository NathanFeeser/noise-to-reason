# Deploying Noise to Reason

The hosted guide is the same app you run locally, packaged as a container (`Dockerfile`) and started in
**public mode** (`ATLAS_PUBLIC=1`):

- It serves the trained `default` run read-only. Every chapter still runs the model live, on the CPU.
- Full training runs are turned off. The Training Lab shows a note that points visitors to the code instead.
- Only existing runs can be read, free-text inputs are capped, and each visitor gets at most 240 API requests per minute.

We host it on **Google Cloud Run**, which is free within its monthly allowance.

## 1. Try the container locally (optional)

This needs Docker Desktop running.

```bash
docker build -t noise-to-reason .
docker run --rm -p 7860:7860 noise-to-reason
```

Open http://localhost:7860. The welcome page should say "You are reading the hosted copy".

## 2. One-time setup

1. Install Google's command-line tool and log in:
   ```bash
   brew install --cask gcloud-cli
   gcloud auth login
   ```
2. Create a project just for the guide. Project IDs are unique across all of Google Cloud, so pick your own:
   ```bash
   gcloud projects create YOUR-PROJECT-ID --name="Noise to Reason"
   ```
3. Turn on billing for it at `https://console.cloud.google.com/billing/linkedaccount?project=YOUR-PROJECT-ID`.
   Cloud Run's free allowance only applies to projects with billing on.
4. Recommended: in the console, set a small budget alert (Billing → Budgets & alerts, for example $1).
   You'll be emailed if usage ever goes past the free allowance.

## 3. Deploy

```bash
scripts/deploy_cloudrun.sh YOUR-PROJECT-ID            # optional 2nd argument: region, default us-central1
```

The script does three things:

- It turns on the Cloud Run, Cloud Build and Artifact Registry services.
- It uploads this folder. `.gcloudignore` decides what goes up: code, web files and `runs/default`, but not other runs or `docs/`.
- Cloud Build builds the container, and Cloud Run serves it. At the end the script prints the site's `https://…run.app` address.

The first deploy takes about 5–10 minutes. If it asks to create the `cloud-run-source-deploy` container repository, answer **Y**.

**To update the site,** run the same command again after changing code or retraining `runs/default`. It builds a new
version and switches traffic to it when it's ready.

## Settings

The Cloud Run service is still called `llm-atlas`, the project's original name. It keeps that name because the domain is
mapped to it: a rename would mean a new service and a new domain mapping. Visitors never see this name.

The script sets these flags on the Cloud Run service:

| setting | value | why |
|---|---|---|
| `--max-instances` | 1 | caps how much the service can ever run at once (and so what it can cost) |
| `--min-instances` | 0 | shuts down when idle; the first visit after a quiet spell waits a few seconds |
| `--cpu`, `--memory` | 1 CPU, 1 GiB | the container uses about 200 MB |
| `--concurrency` | 20 | requests one instance handles at once |

You can change the app's own settings without redeploying. A redeploy keeps them.

```bash
gcloud run services update llm-atlas --region us-central1 --update-env-vars KEY=VALUE
```

| variable | default | meaning |
|---|---|---|
| `ATLAS_SOURCE_URL` | the GitHub repository | link to the code, shown in the Training Lab and on the welcome page |
| `ATLAS_SITE_URL` | `https://noisetoreason.com` | the public address, used for canonical links, social tags, `robots.txt` and `sitemap.xml` |
| `ATLAS_REPO_URL` | `https://github.com/NathanFeeser/noise-to-reason` | the GitHub repository that the "View on GitHub" links under each code block point into (branch `main`) |
| `ATLAS_RATE_PER_MIN` | 240 | API requests allowed per visitor per minute |
| `ATLAS_TORCH_THREADS` | 1 | PyTorch CPU threads per request (1 is fastest for this tiny model) |

## Custom domain

The live site is at **https://noisetoreason.com**. The domain is registered at Spaceship, and `www.` points to the same
service. Cloud Run's domain mapping costs nothing extra, and Google issues and renews the HTTPS certificate. Domain mapping
is a Preview feature, available only in some regions, us-central1 among them.

Steps used, once per domain:

1. **Prove ownership.** Run `gcloud domains verify noisetoreason.com`. It opens Google Search Console, which gives a
   `google-site-verification=…` TXT record. Add it at the registrar with host `@`, then click Verify. Use the same Google
   account as `gcloud`, and keep the TXT record afterwards.
2. **Map the domain to the service.** This needs the gcloud beta commands (`gcloud components install beta`):
   ```bash
   gcloud beta run domain-mappings create --service llm-atlas --domain noisetoreason.com --region us-central1
   gcloud beta run domain-mappings create --service llm-atlas --domain www.noisetoreason.com --region us-central1
   ```
3. **Add the DNS records it prints at the registrar,** after deleting any default parking records:
   - for `@`: A `216.239.32.21`, `216.239.34.21`, `216.239.36.21`, `216.239.38.21`, and AAAA `2001:4860:4802:32::15`, `…:34::15`, `…:36::15`, `…:38::15`;
   - for `www`: CNAME `ghs.googlehosted.com.`
4. **Wait for the certificate.** It is issued 15 minutes to a few hours after the records are visible. Check with:
   ```bash
   gcloud beta run domain-mappings describe --domain noisetoreason.com --region us-central1 --format 'yaml(status.conditions)'
   ```

Redeploys keep the mapping; nothing needs redoing.

## Checking on it

```bash
gcloud run services describe llm-atlas --region us-central1 --format 'value(status.url)'   # the address
gcloud run services logs read llm-atlas --region us-central1 --limit 50                     # recent logs
curl -s https://YOUR-ADDRESS/api/status | head -c 200                                       # should include "public":true
```

## Cost

At this guide's traffic, it should stay inside Cloud Run's free monthly allowance: 180,000 vCPU-seconds,
360,000 GiB-seconds of memory and 2 million requests. With billing per request, the service is only billed while it is
answering a request.

The container image is about 365 MB in Artifact Registry, under the free 0.5 GB of storage. Each redeploy adds a new image,
and most of its layers are shared with the previous one. If storage ever grows past the free amount, delete old images in the
console (Artifact Registry → `cloud-run-source-deploy`).

## Taking it down

```bash
gcloud beta run domain-mappings delete --domain noisetoreason.com --region us-central1      # and www.noisetoreason.com
gcloud run services delete llm-atlas --region us-central1
gcloud artifacts repositories delete cloud-run-source-deploy --location us-central1   # the stored images
```

To remove everything, delete the whole project: `gcloud projects delete YOUR-PROJECT-ID`.

## Other hosts we looked at (December 2026)

- **Hugging Face Spaces:** Docker Spaces now need a PRO subscription. `scripts/deploy_space.py` still works with one.
- **Cloudflare:** Containers need the paid Workers plan. The free Workers plan can't run PyTorch, with its 10 ms CPU limit
  per request and 128 MB of memory. Cloudflare Pages would only work if the model were rewritten to run in the browser.
- **Render (free):** sleeps after 15 minutes and wakes slowly, and has only a fraction of a CPU.
