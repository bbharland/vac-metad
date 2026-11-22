## Obsidian
```   ctrl-e    Toggle edit/read mode```

New vault:
* Close Obsidian first! (avoids settings being overwritten on quit)
```bash
VAULTNAME=Recipes # Edit here!
mkdir ~/obsidian/"$VAULTNAME"
cp -r ~/obsidian/vac-metad/.obsidian ~/obsidian/"$VAULTNAME"/
rm ~/obsidian/"$VAULTNAME"/.obsidian/workspace.json
```
* Then:
1. Open Obsidian → vault switcher → "Open folder as vault" → pick the new folder
   (NOT "Create new vault" — that gives a blank .obsidian)
2. If a Settings/plugins screen pops up: toggle on any community plugins
   (they clone in disabled by default), then close Settings.
3. Ctrl-= (or Ctrl+scroll) to fix zoom to taste.
   NOTE: zoom won't survive a full quit/reopen (known Linux bug, reported).
   Fix once: `body { zoom: 1.2; }` as a CSS snippet in vac-metad, enable it
   under Settings → Appearance → CSS snippets — it'll clone forward and
   survive restarts, unlike Ctrl-= zoom.
4. Window size: already handled globally via the KDE window rule for
   "obsidian" — nothing to do per-vault.

## git 
```bash
# commit against current working tree (trucating hash ok)
git difftool fcf30a9 -- src/kernel.py 
# against HEAD or some other commit
git difftool fcf30a9 HEAD -- src/kernel.py
git difftool fcf30a96 a1b2c3d4 -- src/kernel.py
# for notebooks
nbdiff-web file.ipynb
```
## Reloading modules
```python
import importlib
import src.module
importlib.reload(src.module)

from src.module import func
```
## Testing
```bash
uv run pytest -q
```
`pytest` will look inside `pyproject.toml` to find test files and run them.  Use the .venv python environment.

## uv

https://realpython.com/python-uv/#using-uv-for-dependency-management

Installation, updating
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install
which uv                                          # ~/.local/bin/uv
uv --version                                      # current version
uv self update                                    # updates from github
```
```toml
# ~/.config/uv/uv.toml -- never build venvs on system Python
python-preference = "only-managed"
```

New uv project
```bash
uv init my_project                # pyproject.toml, .python-version, main.py, README.md, .git
cd my_project
uv python pin 3.12                # set project's Python (writes .python-version)
                                  # .venv and uv.lock are created by first uv add/sync/run
```

Install pkg & update `pyproject.toml` and `uv.lock`
```bash
uv add torch torchvision          # CUDA index: see pyproject.toml block below
uv add jupyterlab ipykernel
uv add "openmm[cuda12]" mdtraj tqdm matplotlib

uv run python -m ipykernel install --user --name=my_project_venv --display-name="Project (.venv)"   # register kernel
uv run python -m openmm.testInstallation
uv run python script.py           # run a script in the project venv
```

```toml
# pyproject.toml -- pin torch to the CUDA index
[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cu126" }
torchvision = { index = "pytorch-cu126" }
```

Other commands
```bash
uv add --dev <pkg>                # add package only for development
uv lock --upgrade-package <pkg>   # upgrade one pkg (then uv sync)
uv remove <pkg>
uv pip list
uv tree                           # dependency tree
uv help <cmd>                     # like 'man'
uv lock                           # generate lock file or resolve pkgs
uv sync                           # make .venv match uv.lock (also: fresh clone)
uv python install 3.12            # download a uv-managed Python
uv cache prune                    # trim ~/.cache/uv
```