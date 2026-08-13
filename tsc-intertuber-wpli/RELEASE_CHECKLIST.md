# Public release checklist

Before pushing this repository to GitHub:

- [ ] Run `python tools/privacy_scan.py` and confirm that it passes.
- [ ] Confirm that no EDF/BDF/FIF files are staged.
- [ ] Confirm that no MRI/CT/coordinate files are staged.
- [ ] Confirm that no study-specific `studies.csv` or channel annotation files are staged.
- [ ] Confirm that no generated `*_wPLI.xlsx` files are staged.
- [ ] Confirm that no notebook with execution outputs is staged.
- [ ] Run `git status --short` and inspect every staged file manually.
- [ ] Run the automated tests after installing the package: `python -m pytest -q`.
- [ ] Add the final GitHub URL to the manuscript Data Availability statement.
- [ ] Create a release/tag corresponding to the submitted manuscript version.
