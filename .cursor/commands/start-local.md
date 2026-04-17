---
name: start-local
description: Set up a local Python environment with uv (Python 3.10+, venv, install requirements). Use when onboarding or when the user invokes /start-local.
---

# Start local environment

## Goal

From the **repository root**, in a fresh terminal, set up a working local environment:

1. Confirm Python is 3.10 or newer.
2. Create and activate a `.venv` with `uv`.
3. Install dependencies from `requirements.txt` with no errors.

## Steps (run these)

1. **Check Python version**

   ```bash
   python3 --version
   ```

   Fail if the reported version is below 3.10.

2. **Create and activate the virtual environment**

   - macOS / Linux:

     ```bash
     uv venv .venv && source .venv/bin/activate
     ```

   - Windows (PowerShell or cmd):

     ```bash
     uv venv .venv
     ```

     Then activate: `.venv\Scripts\activate` (PowerShell) or `.venv\Scripts\activate.bat` (cmd).

3. **Install requirements**

   ```bash
   uv pip install -r requirements.txt
   ```

   Resolve any errors before continuing.

## Output

Summarize what ran, the Python version seen, and whether install completed cleanly. If something fails, quote the relevant error and suggest the minimal fix.
