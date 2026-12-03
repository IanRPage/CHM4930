# Hosting the inference server on personal compute

The deployed backend reaches the server through a named Cloudflare Tunnel
(quick tunnels change URL on every restart).

1. Download a published version (`python drivers/download_mufu.py`) or point at an
   immutable run's checkpoints directory, e.g. `~/.local/share/mufu/<version>/` or
   `runs/<run_id>/checkpoints/`. Each run folder in `runs/<run_id>/` is write-once.
   To ship a new model, point `MUFU_CHECKPOINT_DIR` at the new version or run's
   `checkpoints/` folder and restart the server.
2. Put the env vars in `~/.config/mufu/server.env` (`chmod 600`), with
   `MUFU_CHECKPOINT_DIR` set to that folder's absolute path, and
   `HF_HUB_OFFLINE=1`. Start the server once without it first: the first start downloads
   MolFormer into the Hugging Face cache, and offline mode can't start without it.
3. Create the tunnel: `cloudflared tunnel login`,
   `cloudflared tunnel create mufu`, `cloudflared tunnel route dns mufu <hostname>`.
4. `~/.cloudflared/config.yml`:

   ```yaml
   tunnel: mufu
   credentials-file: /home/<user>/.cloudflared/<tunnel-id>.json
   ingress:
     - hostname: <hostname>
       service: http://127.0.0.1:8000
     - service: http_status:404
   ```

5. `~/.config/systemd/user/mufu-server.service`:

   ```ini
   [Service]
   WorkingDirectory=%h/<path to repo>/ai
   EnvironmentFile=%h/.config/mufu/server.env
   Environment=PYTHONPATH=src
   ExecStart=<conda env prefix>/bin/python -m mufu_server
   Restart=on-failure
   RestartSec=10

   [Install]
   WantedBy=default.target
   ```

   `mufu-tunnel.service` is the same, with
   `ExecStart=/usr/bin/cloudflared tunnel run mufu` and `Restart=always`.

6. `systemctl --user enable --now mufu-server mufu-tunnel`, and
   `loginctl enable-linger $USER` so they start at boot.
7. Disable suspend on AC power and add an uptime check on
   `https://<hostname>/health` that expects `"status": "ready"`; it returns 200
   with `"loading"` while the model loads.

Keep the key and `~/.cloudflared/*.json` out of the repo.

## Serving with ONNX Runtime

Run these commands from `ai/` with the dependencies in `environment.yml` installed.
Download the promoted release with `python drivers/download_mufu.py` or use a
complete local training run with its five checkpoints, calibration sidecars and
`run.json`. The training commit must be present in the local Git history.

```sh
python drivers/export_onnx.py
python drivers/verify_onnx.py
```

Both commands accept `--run-dir PATH`. Export writes ten graphs and a manifest
under `checkpoints/onnx/`. Verification compares PyTorch and ONNX point values
and calibration intervals, then exercises both runtimes through the HTTP API.

Set `MUFU_CHECKPOINT_DIR` to the run's `checkpoints/` folder (or use `MUFU_HF_REPO`
and `MUFU_MODEL_VERSION`) when starting the server. The default `MUFU_RUNTIME=auto`
uses ONNX when `MUFU_DEVICE=cpu`, both `onnx` and `onnxruntime` are installed, and
the checkpoint directory contains `onnx/`. Otherwise, it uses PyTorch. Set
`MUFU_RUNTIME=pytorch` or `MUFU_RUNTIME=onnx` to force a runtime. Explicit ONNX mode
requires `MUFU_DEVICE=cpu` and an `onnx/` bundle in the checkpoint directory or
pinned Hugging Face tag.

The frozen PyTorch MoLFormer encoder provides one batch of embeddings shared by all
five ONNX members. The MC graphs take independent dropout keep masks generated from
a request-local seed.

To verify an offline release after generating `ensemble_metrics.csv`, run:

```sh
HF_HUB_OFFLINE=1 python drivers/publish_mufu.py patch --dry-run --tag v1.1.2 --require-onnx
```
