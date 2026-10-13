# PXI — Prajapatt eXtreme Intelligence

# Brand: `PXI`

Full name/tagline: `Prajapatt eXtreme Intelligence`.

The chat API can use your separately hosted, PXI-finetuned model as its
primary model, with a remote Ollama server as fallback. Configure
`PRAJAPATT_PRIMARY_BASE_URL` to use that hosted primary. If it is unset, the API
uses a trained Prajapatt JAX checkpoint bundled with the API as primary. The API
never starts a model server or downloads model weights on the machine running
this gateway.

## Hosted configuration

Set these environment variables in the hosting service:

- `PRAJAPATT_API_KEYS`: JSON object mapping API keys (at least 32 characters) to
  user IDs, for example `{"replace-with-a-long-secret":"user-1"}`.
- `PRAJAPATT_PRIMARY_BASE_URL`: HTTPS base URL of **your own hosted** OpenAI
  chat-completions-compatible inference server (for example a vLLM service you
  deploy yourself). This keeps large-model inference on your cloud GPU service,
  not on this API gateway or your laptop. The model loaded by that service
  should be your Prajapatt fine-tune/adapter.
- `PRAJAPATT_PRIMARY_MODEL`: model/deployment name served by the primary URL;
  defaults to `prajapatt-finetuned`.
- `PRAJAPATT_PRIMARY_API_KEY`: optional bearer credential for your private
  primary inference service. Keep it in the host's secret settings.
- `PRAJAPATT_PRIMARY_TIMEOUT_SECONDS`: primary request timeout; defaults to
  `120`.
- `OLLAMA_BASE_URL`: reachable HTTP(S) base URL of your Ollama server, such as
  `https://ollama.example.com`. There is no localhost default; keep Ollama on a
  separate hosted machine/service, not on your laptop.
- `OLLAMA_MODEL`: model already available on that Ollama server; defaults to
  `llama3.2`.
- `OLLAMA_TIMEOUT_SECONDS`: fallback request timeout in seconds; defaults to
  `120`.
- `PRAJAPATT_JAX_MODEL_ID`: optional release ID if the training registry has
  multiple Prajapatt releases.

## Render auto-deploy

`render.yaml` defines the PXI API as a Render web service. In Render, create a
Blueprint from this repository and select `server/render.yaml` as its Blueprint
file. The GitHub Actions workflow is at `server/.github/workflows/server-ci.yml`
as requested. GitHub Actions discovers it automatically only if `server/` is
the root of its own GitHub repository; if this project is pushed as one parent
repository, GitHub requires the workflow under the parent repository's
`.github/workflows/` instead. Render's `autoDeployTrigger: commit` independently
deploys each commit on the connected branch. Render builds the container from
`server/Dockerfile`; `.dockerignore` keeps model weights, datasets, and local
environments out of the image. The container installs only the lightweight
gateway requirements; its entrypoint prepares persistent-disk permissions and
runs the API as a non-root user. It reads Render's `PORT`, checks `/health`,
and stores SQLite memory on the persistent disk mounted at `/var/data`.

Render generates `PRAJAPATT_API_KEY` for API-client authentication when the
Blueprint creates the service. Send that value in the Authorization header (or
the `X-API-Key` header) when calling PXI; never put secrets in source control. The
`PRAJAPATT_API_KEYS` JSON map remains supported for managing multiple API users.
Enter model service credentials in Render's environment settings. Set
`PRAJAPATT_PRIMARY_BASE_URL` to your hosted PXI-compatible inference endpoint
and `OLLAMA_BASE_URL` to your remote Ollama endpoint before expecting chat
requests to work. The blueprint does not train the model during build or
deployment, and it does not start either model on your laptop. It deploys only
the API gateway; model training and inference must be provided by separately
hosted compute. The persistent disk and selected Render service plan may incur
charges; confirm current pricing in Render before creating the service.

## Efficient model approach

PXI's JAX configuration and its from-scratch training defaults now describe an
approximately 800M-parameter architecture: 40 transformer blocks, hidden size
1280, 20 attention heads, feed-forward size 5120, vocabulary 4096, and maximum
sequence length 2048. The parameter formula for this implementation gives
800,207,360 parameters when the tokenizer reaches the requested vocabulary.
The training code rejects a smaller vocabulary instead of silently claiming
the target size.

This is an **architecture target, not an already trained 800M model**. Merely
changing its dimensions does not give it language ability or make it better
than ChatGPT or Claude. The registry now records the 800M architecture target,
while historical training metrics remain explicitly attached to the legacy
checkpoint; neither old checkpoint file is automatically converted into the
new architecture. Its 800M checkpoint must be trained on a hosted GPU from
suitable data and then deployed.
Training a transformer of this size from scratch can require substantial GPU
memory, time, and much more high-quality data than a small demo dataset. The
starter training values are not a validated quality recipe.

For better quality per training dollar, the alternative is to choose a
compatible, openly licensed pretrained instruction model and fine-tune it with
LoRA/QLoRA. QLoRA reduces fine-tuning memory; 4-bit quantization reduces
inference memory, with some quality/performance tradeoffs. In that route,
PXI's effective model size is the chosen base model's size, not the adapter's
size; it is not the custom 800M-from-scratch model. Neither route makes a model
free to train/serve or guarantees GPT/Claude-level results. Evaluate on held-out
and task-specific tests before making quality comparisons.

### Hosted fine-tuning workflow

`training/finetune_qlora.py` is an optional, separate Linux/CUDA training path;
it requires a CUDA GPU and the hosted-training opt-in. Its default is a 3B
instruction model for experimentation, not PXI-800M. Choose and verify the
base model's licence before training or deployment. Pass a different compatible
base model ID with `--base-model` when needed; memory depends on the base
architecture, sequence length, and GPU. The script downloads base weights on
the hosted training machine, reads JSON/JSONL records, creates a 4-bit NF4
QLoRA adapter, and saves the adapter plus metadata under `models/adapters/`.
It does not overwrite an existing named adapter.

For training data, use a separate curated JSONL file on the hosted GPU machine.
Each row can contain `{"question":"...","answer":"..."}`,
`{"prompt":"...","response":"..."}`, or a `messages` array with user and
assistant roles. A `text` field is accepted as a text-continuation example.
Do not include private conversations, API keys, personal data, or evaluation
examples in the training set. The script holds out a validation split and
records evaluation loss; that is not a substitute for a task-specific quality
evaluation.

Training commands below are instructions for a **hosted Linux GPU machine
only**; they have not been run from this laptop. The custom PXI-800M JAX
training script is `python -m training.train`; the optional QLoRA example is:

```sh
python -m pip install -r requirements-qlora.txt
PRAJAPATT_HOSTED_TRAINING=1 python -m training.finetune_qlora \
  --base-model Qwen/Qwen2.5-3B-Instruct \
  --data /workspace/prajapatt-curated.jsonl \
  --name prajapatt-qlora
```

For custom JAX training, install the JAX/Flax dependencies in the hosted GPU
image, set `PRAJAPATT_HOSTED_TRAINING=1` there, and provide a curated dataset to
`python -m training.train --data /workspace/prajapatt-curated.jsonl`. The
script refuses to train unless the opt-in is set and JAX reports a GPU backend.
Do not set that opt-in or run either trainer on the laptop.

As a rough planning starting point, 3B QLoRA at the default sequence length
often needs a hosted GPU in the 12-16 GB VRAM range; 7B may need around 24 GB
and 14B around 48 GB. These are estimates, not guarantees—actual demand changes
with the model, GPU, batch/sequence settings, and library versions. A
quantized inference model also needs extra VRAM for runtime overhead and its
context/KV cache.

Install `requirements-qlora.txt` only inside the hosted Linux GPU training
environment. Use a dedicated CUDA GPU job/instance that can be stopped after
training; do not run the training environment on the laptop. The bill is the
GPU provider's hourly rate multiplied by download, training, and evaluation
time, plus storage/egress and any idle serving time. A stopped training job is
usually much cheaper than keeping a GPU inference service running continuously.
Exact cost needs the selected provider, region, GPU and dataset size; check the
provider's live price before launching.

Run a compatible OpenAI-chat-completions inference service on a separate hosted
GPU machine. For the custom model, serve its trained JAX release with a
compatible JAX inference service. For QLoRA, use a service such as vLLM with
LoRA serving enabled, loading the same base model and the saved adapter. Keep
that service on a private network or protect it
with a secret; expose HTTPS through a protected reverse proxy, not a public
unauthenticated inference port. For a vLLM installation that supports LoRA
serving, the launch shape is:

```sh
vllm serve "$BASE_MODEL" \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-lora \
  --lora-modules prajapatt-finetuned="$ADAPTER_PATH" \
  --max-lora-rank 16
```

Run it on the hosted GPU machine, with `BASE_MODEL` matching the base model
used for fine-tuning and `ADAPTER_PATH` pointing at the saved adapter. If VRAM
is tight, select a compatible quantized base checkpoint and confirm that the
serving engine supports that quantization together with LoRA. Configure the
gateway with its HTTPS endpoint in
`PRAJAPATT_PRIMARY_BASE_URL`, the exact served name in
`PRAJAPATT_PRIMARY_MODEL`, and the matching credential in
`PRAJAPATT_PRIMARY_API_KEY`. Configure `OLLAMA_BASE_URL` separately for the
remote fallback. The gateway tries the Prajapatt endpoint first; only a
reasoning failure causes it to try Ollama.

This API gateway supports that separation: set `PRAJAPATT_PRIMARY_BASE_URL` to
your own hosted inference service, and it will try that Prajapatt primary before
remote Ollama. The primary service is not an external model API provider; you
deploy and control it and its weights. Do not put the GPU model server on the
laptop. If no hosted URL is set, a complete trained JAX release can still run
inside the API service. If neither primary is present but Ollama is configured,
Ollama is used. If no backend is configured, chat returns HTTP 503.

For a lightweight API gateway deployment, install only `requirements-gateway.txt`.
The package exports are lazy-loaded so using the remote primary does not import
JAX or load the small JAX checkpoint on the gateway. Install the full
`requirements.txt` only if the JAX checkpoint is intended to run in the API
process itself.

Run the API with `python -m api`. It binds to `0.0.0.0` by default for hosted
platform port forwarding; set `PRAJAPATT_API_HOST` to override the bind address
when needed.
