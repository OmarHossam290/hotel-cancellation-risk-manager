# Deploying the app online

The app runs from `app/app.py` and needs only `models/`, `src/`, `data/sample_batch.csv` and `requirements.txt`.
The raw dataset (`data/raw/`) is not needed to run the app and is excluded from Git.

## 1. Put the project on GitHub

The project is already a Git repository. From the project folder, commit any pending changes and push:

```bash
git add -A
git commit -m "Fix leakage, validation and report"
git remote add origin https://github.com/<your-username>/hotel-cancellation-risk-manager.git
git branch -M main
git push -u origin main
```

Create the empty repository on github.com first (no README, no .gitignore, no license, so the push does not conflict).

## 2. Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with GitHub.
2. Click **Create app** → **Deploy a public app from GitHub**.
3. Fill in:
   - Repository: `<your-username>/hotel-cancellation-risk-manager`
   - Branch: `main`
   - Main file path: `app/app.py`
4. Open **Advanced settings** and choose Python **3.12**.
5. Click **Deploy**. The first start takes a few minutes while the packages install.

When it is ready you get a link like `https://<name>.streamlit.app`.

## 3. Add the link to the project

Replace the placeholder in `README.md` (section "Deployment") and in `REPORT.md` (section 10) with the real link, then commit and push:

```bash
git add README.md REPORT.md
git commit -m "Add deployed app link"
git push
```

## If the deployment fails

- **Package install error:** the pins in `requirements.txt` come from the development machine. If one version is not available on the cloud, replace the `==` pin with `>=` for that package and push again.
- **"Feature schema mismatch" message:** the committed `models/` folder is out of date. Re-run `scripts/05_final_evaluate.py` and `scripts/07_build_app_assets.py`, then commit the `models/` folder.
- **Blank page or crash:** open **Manage app → Logs** on Streamlit Cloud and read the last error.
