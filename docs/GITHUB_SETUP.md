# Push to GitHub

```bash
cd greencloudops
git init -b main
git add .
git commit -m "feat: GreenCloudOps v1.0 pipeline (forecast, CA-SPTS, explainability, API, dashboard, CI)"
# create an EMPTY repo on github.com first (no README), then:
git remote add origin https://github.com/<you>/greencloudops.git
git push -u origin main
git checkout -b dev && git push -u origin dev
```
After the push, open **Actions**: `CI` runs lint → tests (py3.10–3.12) → quick pipeline → Docker build + `/health`.
Run the **Full experiment** workflow manually to get the results artifact. Release: `git tag v1.0.0 && git push --tags`.

Daily flow: `git checkout -b feature/<name>` → commit → PR into `dev` → merge to `main` when CI is green.
