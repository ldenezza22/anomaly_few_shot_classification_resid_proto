I assume the grader will have uv access. If not, please install it at
https://docs.astral.sh/uv/getting-started/installation/.

To create the venv:
```bash
uv sync
```

To run the final experiment, please perform the following:

```bash
uv run scripts/final_experiment.py
```

This will re-create all graphs made for the final report. If no models or descriptors are cached,
this may take a while. Please do not run this on a CPU only device for your own sanity.
