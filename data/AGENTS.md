# Data: for agents using the data

- `code/prepare_data.py` is the only thing that writes `data/splits/`. Change the script, never the files.
- `data/splits/` is not in git. `data/sample/` holds the first 20 lines of each split and is regenerated with the splits.
- `data/data.md` is the course-required data description; update it whenever the script's output changes.
- Ask the user before deleting or replacing data.
