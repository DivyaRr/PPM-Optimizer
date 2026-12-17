# PM Recommendation Engine (Local)

Local Flask app for inspecting recurring reactive maintenance patterns against preventive maintenance (PM) checklists and comparing original vs. simplified PM steps for **Uber**.

## 1. Folder Structure

Place the files in a single folder with this exact layout:

```text
pm_suggest/
  app.py
  index.html
  requirements.txt
  .env.example
  .env                        # create locally (do not share credentials)
  data/
    si/
      Uber_steps.csv
      Uber_requests.csv
  simplified/
    Uber_steps.xlsx           # optional; needed for the PM Simplifier tab
```

## 2. Pre-Processing & Setup

1. **Create `.env`**: Copy `.env.example` to `.env` and add your CBRE API credentials:
   ```env
   CBRE_USERNAME=your_username
   CBRE_PASSWORD=your_password
   ```
   *(Dropdowns and KPI counts will load without credentials, but running asset analysis requires valid CBRE API credentials.)*
2. **Verify data files**: Ensure `Uber_steps.csv` and `Uber_requests.csv` are inside `data/si/`. If using the **PM Simplifier** tab, ensure `Uber_steps.xlsx` is inside `simplified/`.
3. **Check port**: The server runs on `http://localhost:5001` by default. Change `PORT` near the top of `app.py` if `5001` is already in use.

## 3. Run in Terminal

```bash
cd /path/to/pm_suggest
python3 -m pip install -r requirements.txt
python3 app.py
```

Once the server starts, open **`http://localhost:5001`** in your browser.