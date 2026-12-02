# MiniLlama tests

All tests use the Python standard library (`unittest` / `unittest.mock`). No extra packages are required for the core suite. Run everything from the project root.

## Unit tests (default)

```
python -m unittest discover -s tests -v
```

That command is the one to use. It collects `test_unit_*.py` and `test_live.py`. The live test is skipped unless `MINILLAMA_LIVE=1`, so a normal run never loads a model or touches the GPUs.

To run only the `unittest` modules (without `pytest`):

```
python -m unittest discover -s tests -v -p "test_unit_*.py"
```

A single file:

```
python -m unittest tests.test_unit_models tests.test_unit_server tests.test_unit_cli tests.test_unit_cli_rm tests.test_unit_daemon -v
```

These tests patch `APPDATA`, `LOCALAPPDATA`, `USERPROFILE` and `OLLAMA_MODELS` to a temporary directory. They must not write to the real `%LOCALAPPDATA%\MiniLlama` folder and they must not start a real `llama-server.exe`.

## Live end-to-end test (opt-in, uses the real GPUs)

This loads the configured local GGUF model, calls `/api/generate`, `/api/chat` and `/v1/chat/completions`, then unloads and checks `nvidia-smi` for freed VRAM. Only run it when your GPUs are free.

```
set MINILLAMA_LIVE=1
python -m unittest tests.test_live -v
```

PowerShell:

```
$env:MINILLAMA_LIVE=1
python -m unittest tests.test_live -v
```

## Layout

| File | What it covers |
|---|---|
| `helpers.py` | Temp-dir isolation, CLI runner, fake llama-server, real-dir guard (not collected as tests) |
| `test_unit_models.py` | Ollama takeover, hard links, host-folder scan, safe-uninstall messages, `rm` isolation |
| `test_unit_server.py` | `--fit on` / no `-ngl 999`, flash attention, Turbo f16 KV cache and RAM-safe fallback, proxy API, `keep_alive: 0` |
| `test_unit_cli.py` | `unload`, `stop` (port freed), `restart`, `status`, `kill` (never unrelated PIDs) |
| `test_unit_cli_rm.py` | `rm` y/n, `--trash`, `trash list` / `trash empty`, refuse if loaded |
| `test_unit_daemon.py` | Daemon starts with no model, keep_alive unload, reload, idle-unload default off |
| `test_unit_net_whitelist.py` | Domain-suffix whitelist, blocked lookalikes, redirect + Auth drop, failed sha256 cleanup |
| `test_live.py` | Opt-in real-model run (`MINILLAMA_LIVE=1`) |

Additional tests (`test_dev2_*.py`, `test_dev3_*.py`, etc.) use pytest. If you have a venv with pytest:

```
.venv\Scripts\python -m pytest tests -q
```

That will run both styles. Do not add a `conftest.py` here; fixtures for this suite live in `helpers.py`.
