# How to put India Flood AI on GitHub (no commands needed)

This guide uses only the GitHub website. It takes about 10 minutes, plus about 30 minutes of
waiting while GitHub builds the Windows and Linux apps for you.

## 1. Create the project page
1. Go to **github.com** and sign in. Make a free account first if you don't have one.
2. Click the **+** at the top right, then **New repository**.
3. Fill in:
   - **Repository name:** `india-flood-ai`
   - **Description:** `Open-source flood early warning for every district in India`
   - Choose **Public**.
   - **Leave everything else unticked.** Don't add a README, .gitignore or licence: this folder
     already has them.
4. Click **Create repository**.

## 2. Upload the files
1. On the new, empty page, click the link **uploading an existing file**.
2. Open this folder (**Downloads > india-flood-ai**) in your Files app.
3. Press **Ctrl+H** to **show hidden files**. You must see `.github`, `.gitignore` and
   `.gitattributes`: the `.github` folder is what tells GitHub how to build the apps.
4. Press **Ctrl+A** to select everything, and drag it all onto the GitHub page.
5. Wait until every file has uploaded. There are about 80, and the biggest is 8 MB.
6. At the bottom, write `First version` in the box and click **Commit changes**.

Check that the project page now shows the README with the blue drop icon.

## 3. Let GitHub build the Windows and Linux apps
1. On your project page, click **Releases** on the right, then **Create a new release**.
2. Click **Choose a tag**, type `v1.0.0`, and click **Create new tag**.
3. **Release title:** `India Flood AI 1.0.0`. In the description you can write, for example,
   "First release: flood risk for every district in India for the next 7 days."
4. Click **Publish release**.
5. Click the **Actions** tab to watch the build. It takes about 20-40 minutes. A green tick
   means it worked.
6. Go back to **Releases**. Under **Assets** you'll find:
   - `IndiaFloodAI-Setup-1.0.0.exe`: the Windows installer
   - `IndiaFloodAI-Windows-portable.zip`: Windows, no install needed
   - `IndiaFloodAI-x86_64.AppImage`: Linux

Share the release link and people can download the app.

## If something goes wrong
- **The build shows a red cross:** click it to see which step failed. The "Check the built app
  works" step prints the app's self-test report.
- **No Releases or Actions tab:** check that the repository is **Public** and that the `.github`
  folder was uploaded (step 2.3).

## Making a new version later
1. Change the number in the `VERSION` file (for example to `1.1.0`).
2. Upload the changed files to GitHub.
3. Create a new release with a matching tag (`v1.1.0`).
