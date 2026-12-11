<h1 align="center">Reality Check · VisionIK Policy</h1>

<p align="center"><b>Turn camera observations into one robot action at a time.</b></p>

![The actual VisionIK self-test running locally in contract-only mode](docs/readme/overview.jpg)

## ▍The demo

![Terminal output from the VisionIK manifest, sample server, and HTTP checks](docs/readme/demo.gif)

The GIF shows the key-free local contract self-test. It does not run model inference: `load()` and `act()` need the model snapshot mounted as weights.

```mermaid
flowchart LR
    A["Current and goal camera views"] --> B["VisionIK policy"]
    B --> C["One joint-delta action"]
    C --> D["Next observation"]
```

## ▍MuJoCo rollouts

| Tray · completed (seed 4) | Fixture · failed attempt (seed 0) |
| --- | --- |
| ![The scripted expert places a bolt in the tray](docs/assets/tray-demo.gif) | ![The scripted expert attempts to align a fastener with the fixture](docs/assets/fixture-demo.gif) |

These clips show the factory’s offline scripted expert in simulation, not the submitted VisionIK policy. The fixture clip is an excerpt from a run that did not complete.

## ▍Weights and submission

Use the public Hugging Face weights
[`Zakee47/rc-devin-visionik-policy`](https://huggingface.co/Zakee47/rc-devin-visionik-policy/tree/77d74903f7d2b6a7a31389994f19e97864a9bf1c)
at commit `77d74903f7d2b6a7a31389994f19e97864a9bf1c`. The snapshot is mounted
at `/weights`; no weights are stored in this Git repository.

Copy this folder into a new public GitHub repository; it becomes your policy
project. Rules and limits are in [`contestants/RULES.md`](../contestants/RULES.md),
the full submission guide in [`contestants/SUBMIT.md`](../contestants/SUBMIT.md)
and the HTTP contract in [`docs/api.md`](../docs/api.md).

Judging runs your policy in the published image with no internet access. Use its installed packages
or permissible pure-Python code included in your repository; requirements files do not install new
dependencies. Load all model files from the mounted `/weights` snapshot. See the
[image package list](../contestants/KNOWN-ISSUES.md#packages) and
[submission guide](../contestants/SUBMIT.md#import-paths-working-directory-and-the-sandbox).

## The path

1. **Edit `policy/example.py`.** `load()` reads your model from `/weights`
   (your Hugging Face snapshot, mounted read-only); `act(obs)` returns one
   action per control step. `manifest.json` names the class:
   `"entry_point": "policy.example:ExamplePolicy"`.
2. **Upload your weights** to your own public, ungated Hugging Face model repo (safetensors
   recommended; no archives). Gated repos cannot be submitted. Upload pretrained weights even when unchanged.
   Everything `load()` reads goes in that one repo; the
   repo root is `/weights` and several models go in subfolders (`/weights/<subfolder>`,
   [your model](../contestants/SUBMIT.md#your-model)). Every judged run downloads the
   pinned commit again, so keep the repo public and the commit intact until results
   are final. To try the
   flow before you have a model, `python3 scripts/make_example_weights.py OUT_DIR`
   writes a checkpoint the example loads (standard library only; no torch needed);
   practice runs it with `--weights-dir OUT_DIR` and no `--model`.
3. **Test locally.** `python3 scripts/selftest.py --weights DIR` (your model snapshot) must end with
   `ALL PASS`: it runs your `load()` and `act()` on a real step-0 observation. `CONTRACT ONLY: …`
   means they did not run here, and says why and what to do; `FAILED: …` names the first failed check.
   Optional: run your real model on the public tasks with the practice tool
   ([PRACTICE.md](../contestants/PRACTICE.md)).
4. **Push and submit.** Push to public GitHub, then submit the repository URL,
   a branch, tag or commit, and the model link in the dashboard
   ([SUBMIT.md, Steps](../contestants/SUBMIT.md#steps)).

Never commit weights; `.gitignore` already excludes common checkpoint files.

## What is in here

This release uses the public weights snapshot
`Zakee47/rc-devin-visionik-policy@5f2561b07c5797eadacab4006ac9e76e3c36606b`.
The part detector, target fix and upright grasp are enabled by default. Wrist NBV
is disabled by default and needs separately provisioned twin assets to run.

| Path | What it is |
|---|---|
| `policy/example.py` | The policy you edit: a tiny linear model loaded from `/weights/model.safetensors` |
| `manifest.json` | `contract`, `schema_version` and `entry_point`. The model link you submit in the dashboard selects the model |
| `scripts/selftest.py` | Checks the manifest, your entry point and the HTTP contract; never downloads a model |
| `scripts/make_example_weights.py` | Writes the example checkpoint |
| `scripts/sample_obs/` | The six step-0 current and goal JPEGs the self-test sends to your `act()` |
| `rc_sdk/` | Serves `/healthz`, `/readyz` and `/act` around your `Policy` class. Keep it; judging uses the image's own copy |
| `examples/` | Optional alternatives, below |

## Optional

- **Serve HTTP yourself.** Set `entry_point` to a program (`"serve.py"`) that
  listens on `0.0.0.0:$RC_POLICY_PORT` and implements the contract. Copy both
  files of `examples/server_fastapi/` or `examples/server_stdlib/` to the
  repository root. The self-test starts both examples and checks them.
- **LeRobot SmolVLA.** `examples/smolvla/smolvla.py` wraps `lerobot/smolvla_base`.
  Copy it to `policy/` and set `entry_point` to
  `policy.smolvla:ExamplePolicy`.

The examples show the contract; they are not score baselines.


The washer grasp and sizing release enables `RC_WASHER_SIZE` by default. It keeps the pinned weights revision `5f2561b07c5797eadacab4006ac9e76e3c36606b` and wrist NBV defaults off.


The washer detection release adds eval detection to the washer sizing build. It keeps the pinned weights revision `5f2561b07c5797eadacab4006ac9e76e3c36606b` and wrist NBV defaults off.


The washer lift release lowers the calibrated small-washer rim pickup by 0.65 mm. It pins weights revision `5f2561b07c5797eadacab4006ac9e76e3c36606b` and keeps wrist NBV off by default.


The washer lift and NBV release enables `RC_WRIST_NBV` by default. It pins weights revision `c110a880247a4095d98356c9c096809b56ba2c3c` and loads the twin assets from `/weights/twin_assets`.


The combined release defaults `RC_WASHER_BOLT` and `RC_WRIST_NBV` on. Factory revision: `a23ac3a64993b311939ba995a6acb79c06069334`; weights revision: `c110a880247a4095d98356c9c096809b56ba2c3c`.
