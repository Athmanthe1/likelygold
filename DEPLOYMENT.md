# LikelyGold — Complete Deployment & Security Guide (₹0 Stack)

This guide covers every step to safely publish **LikelyGold** to a **public GitHub repository** and deploy it to **Cloudflare Workers** at **₹0 cost**, plus post-deployment checks and ongoing security hygiene.

---

## 1. Prerequisites

- **Accounts (All Free Tier):**
  - **GitHub Account:** Public repository (gives unlimited free GitHub Actions minutes for the 4× daily forecast and weekly audit schedules).
  - **Cloudflare Account:** Free Workers & Pages plan (`100,000` Worker requests/day, unlimited static asset bandwidth, `10ms` CPU time per request).
  - **Google AI Studio Account:** Free-tier `GEMINI_API_KEY` (used once per scheduled run for news summarization and once per week for the audit report).
  - **Twelve Data Account:** Free-tier `TWELVE_DATA_API_KEY` (`800` API calls/day; used for `USD/INR` live quotes + historical OHLC).
- **Local CLI Tools:**
  - `git` (2.30+)
  - `node` (20+ LTS) & `npm`
  - `python` (3.13 recommended, or your `.venv`)
  - Wrangler CLI (`npx wrangler` inside `web/`)

---

## 2. CRITICAL Pre-Push Security & Git History Cleanup (Do This First!)

> **Why this matters:** An early local commit (`ba09b24`) saved real `GEMINI_API_KEY` and `TWELVE_DATA_API_KEY` values inside `.env.example`. Even though `.env.example` has now been scrubbed in your working tree, **pushing existing git history to a public GitHub repo would expose those old keys in commit history.**

Run these steps **before** pushing to GitHub:

- **1. Rotate both exposed API keys immediately:**
  - In **Google AI Studio**, revoke/delete the old `GEMINI_API_KEY` (`AQ.Ab8RN6...`) and create a brand-new key.
  - In **Twelve Data**, regenerate/rotate the old `TWELVE_DATA_API_KEY` (`bc82aa...`).
  - Update your local `.env` and `web/.dev.vars` (both are gitignored) with the new keys.
- **2. Verify no secrets remain in tracked files:**
  - Ensure `.env` and `web/.dev.vars` are ignored (`git status` must NOT list them).
  - Ensure `.env.example` and `web/.dev.vars.example` contain **blank placeholders only**.
- **3. Squash local history into a clean, secret-free initial commit:**
  - Since you haven't pushed to GitHub yet, create a clean orphan branch and replace `main`:
    ```bash
    git checkout --orphan clean-main
    git add -A
    git status          # Double-check .env and web/.dev.vars are NOT staged
    git commit -m "feat: initial LikelyGold release (clean history)"
    git branch -D main
    git branch -m main
    ```
  - Verify zero keys exist anywhere in the new git history:
    ```bash
    git log --oneline
    git grep -nE "AQ\.|AIza|bc82aa|sk-" || echo "Clean: no keys found"
    ```

---

## 3. Step-by-Step Deployment

### Phase A: Push to Public GitHub & Configure Actions

- **1. Create a public GitHub repository:**
  - On GitHub, click **New repository**, name it `likelygold` (or `likely-gold`), select **Public**, and leave it empty (no README/gitignore).
- **2. Push your clean `main` branch:**
  ```bash
  git remote add origin https://github.com/<your-username>/likelygold.git
  git push -u origin main
  ```
- **3. Add GitHub Actions Repository Secrets:**
  - Go to **Repo → Settings → Secrets and variables → Actions → New repository secret**:
    - `GEMINI_API_KEY` = your newly rotated Gemini API key
    - `TWELVE_DATA_API_KEY` = your newly rotated Twelve Data API key
- **4. Verify GitHub Actions Write Permissions (Needed for Auto-Commits):**
  - Go to **Repo → Settings → Actions → General → Workflow permissions**:
    - Ensure **Read and write permissions** is enabled (the workflows also specify `permissions: contents: write`).
  - Under **Repo → Actions**, confirm both workflows appear:
    - `Update Gold Forecast & News` (`.github/workflows/update_forecast.yml` — runs 4× daily: `8:30 AM`, `12:30 PM`, `5:30 PM`, `10:30 PM IST`)
    - `Weekly Backtest & Self-Audit` (`.github/workflows/retrain_weekly.yml` — runs Sundays `7:30 AM IST`)

### Phase B: Deploy Website & Edge API to Cloudflare Workers

- **1. Authenticate Wrangler with Cloudflare (one-time):**
  ```bash
  cd web
  npx wrangler login
  ```
- **2. Set the Cloudflare Worker secret (live `/api/live-rate` endpoint):**
  ```bash
  npx wrangler secret put TWELVE_DATA_API_KEY
  ```
  - Paste your **new** Twelve Data key when prompted.
  - *(Note: `GEMINI_API_KEY` is NOT needed on Cloudflare—only GitHub Actions uses it.)*
- **3. Build and run your initial production deploy:**
  ```bash
  npm test
  npm run build
  npx wrangler deploy
  ```
  - Wrangler prints your live URL, e.g. `https://likelygold.<your-subdomain>.workers.dev`.
- **4. Enable Automatic Re-Deploys on Every 4× Daily Update (Crucial!):**
  - GitHub Actions commits refreshed `latest.json`, `news.json`, and `scorecard.json` to `main`, so Cloudflare needs to rebuild `web/dist/` whenever `main` updates:
  - **Option 1 (Recommended — Built-in Cloudflare Git Integration):**
    - Open **Cloudflare Dashboard → Workers & Pages → `likelygold` → Settings → Builds & Git → Connect to Git**.
    - Select your `likelygold` GitHub repository and branch `main`.
    - Set **Build command:** `cd web && npm ci && npm run build`
    - Set **Deploy command:** `cd web && npx wrangler deploy`
    - *(Note: `[skip ci]` in GitHub Action commits prevents recursive GitHub Actions loops while still allowing Cloudflare Git Builds to deploy fresh data automatically!)*
  - **Option 2 (Alternative — Deploy directly from GitHub Actions):**
    - Create a Cloudflare API token (**Edit Cloudflare Workers** template), add `CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID` to GitHub Secrets, and add a `cloudflare/wrangler-action@v3` step (`workingDirectory: web`, building `npm ci && npm run build` before deploy).

---

## 4. Post-Deployment Verification Checklist

Run through these checks right after deploying:

- **1. Verify Static Assets & UI:**
  - Open `https://likelygold.<your-subdomain>.workers.dev` on desktop and mobile.
  - Confirm the **LikelyGold** splash animation plays smoothly and reveals the hero card.
  - Toggle **Dark ↔ Light mode** (confirm radial reveal transition and readable contrast).
  - Toggle `24K / 22K / 18K`, `10g / 1g`, and `With 3% GST / Base Rate`.
  - Switch `Tomorrow` → `7 Days` and confirm the **"Heads Up: 7-Day Predictions May Be Wrong"** warning banner + both SVG charts render cleanly.
  - Test **"Will It Hit My Price?"** with a chip (`+1%`) and confirm the ~0.8s simulation state appears before displaying the percentage odds.
- **2. Verify Active Edge Worker (`GET /api/live-rate`):**
  - Open `https://likelygold.<your-subdomain>.workers.dev/api/live-rate`.
  - Confirm HTTP `200` JSON with `xau_usd`, `usd_inr`, `updated_at_utc`, and `rates`.
  - Confirm the UI header shows the green pulsing **`Live · <time> IST`** badge (instead of `Snapshot`).
- **3. Verify Automated GitHub Pipeline End-to-End:**
  - Go to **GitHub → Actions → Update Gold Forecast & News → Run workflow**.
  - Wait ~2–4 minutes for completion; verify a new `"chore: update forecast, news, and ledger [skip ci]"` commit lands on `main`.
  - Verify Cloudflare automatically rebuilds and updates the site timestamp (`generated_at_utc`).
  - Run **Weekly Backtest & Self-Audit → Run workflow** once to confirm [reports/weekly_audit.md](reports/weekly_audit.md) builds cleanly in CI.
- **4. Verify Accuracy Ledger Backfill (Next Day):**
  - After tomorrow's run, inspect [data/ledger.jsonl](data/ledger.jsonl) and `/data/scorecard.json` to confirm yesterday's prediction resolved (`resolved: true`) and updated the footer's 30-day track record.

---

## 5. Website & Repository Security Hardening

- **Secrets & Environment Isolation:**
  - Never commit `.env`, `.env.*`, `.dev.vars`, or paste real keys into `.example` files or workflow YAML.
  - Keep **GitHub Secret Scanning & Push Protection** enabled (**Repo → Settings → Code security** — free for public repos).
  - `GEMINI_API_KEY` stays strictly inside GitHub Actions; the browser and Cloudflare Worker never touch or expose it.
  - `TWELVE_DATA_API_KEY` on Cloudflare lives strictly inside encrypted Worker Secrets (`env.TWELVE_DATA_API_KEY`) and is never sent in `/api/live-rate` responses.
- **Free-Tier Quota & Abuse Protection:**
  - `web/worker/index.js` caches `/api/live-rate` at the Cloudflare edge for **180 seconds** (`EDGE_CACHE_TTL_SECONDS`), capping Twelve Data calls well below 480/day even under heavy traffic.
  - If you ever get a traffic spike or custom domain abuse, enable a **Cloudflare WAF Rate Limiting Rule** (free tier includes 1 rule: e.g., rate-limit `/api/live-rate` to 30 requests/min per IP) and set **Security Level** to *Medium* in Cloudflare Dashboard.
  - Keep Worker logic strictly lightweight (no heavy math/ML in `web/worker/index.js`) to stay well under Cloudflare's 10ms free-tier CPU limit.
- **Model & Content Safety Guardrails:**
  - **Read-Only Weekly Audit:** `engine/weekly_audit.py` is strictly read-only—it writes diagnostic recommendations to `reports/weekly_audit.md` and never auto-mutates `constants.py` or production weights.
  - **Plain-English / Zero-Jargon Guard:** Both Python tests (`tests/`) and Vitest (`web/src/__tests__/goldApp.test.tsx`) enforce schema validity and block statistical jargon from reaching end users.
  - **Key Rotation Cadence:** Rotate `GEMINI_API_KEY` and `TWELVE_DATA_API_KEY` every 90 days (or immediately if accidentally pasted into logs/issues).
