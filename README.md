# Reproducing the SimpleCPU scheduler measurements

Use a Linux NVIDIA environment with vLLM `49130c548905a096cc70e91a16de356e1ac4b834` and its matching native extensions, Python 3.14.10, torch 2.14.0+cu132, FlashInfer 0.7.7 and transformers 5.25.1. The host used Intel Xeon 6776P CPUs and B300 SXM6 GPUs. The CPU and GLM runs predate a test-only move. The manager files are byte-identical to the ones used here.

From the artifact root, `sha256sum -c SHA256SUMS` checks the inputs. For offline recalculation use `(cd qwen && python audit.py)` and `(cd glm && python audit.py)` with Python 3.13 and NumPy 2.1.3. The GLM archives preserve the raw synthetic requests and timings. Server logs are filtered to the group, mode and selector-binding lines used in the audit. The Qwen directory contains the original per-wave benchmark JSON, metric snapshots, engine CPU snapshots and cache probes. CPU timings in `cpu/cpu64.log` are in microseconds.

## Setup for new runs

Run inside a private, network-isolated environment with an empty /bench work directory. Use separate scratch directories for each experiment. Provide the model at /bench/model, Python with matching vLLM native libraries and test dependencies at /bench/.venv, and two source trees at /bench/src/main and /bench/src/21. The latter must contain the supplied patch applied to the same commit. Build both trees from the same source or use the same matching wheel's prebuilt extensions in both. With a checkout and the artifact mounted at /artifact, a typical source setup is

```bash
git worktree add --detach /bench/src/main 49130c548905a096cc70e91a16de356e1ac4b834
git worktree add --detach /bench/src/21 49130c548905a096cc70e91a16de356e1ac4b834
git -C /bench/src/21 apply --whitespace=error /artifact/skip-incomplete-eager-blocks.patch
cd /bench
source .venv/bin/activate
for arm in main 21; do
  PYTHONPATH=/bench/src/$arm:/bench/runtime python -c 'import vllm,vllm._C; print(vllm.__version__,vllm.__file__,vllm._C.__file__)'
done
```

The import check requires matching extensions under each source tree. The lab used the same prebuilt wheel for both, linked missing files into each checkout and placed additional dependencies under /bench/runtime. Keep developer mode restricted to loopback in these isolated benchmarks. Cache the test fixtures including facebook/opt-125m under HF_HOME=/bench before running offline.

## CPU and regression

```bash
cd /bench
cp /artifact/glm/environment.sh /artifact/cpu/cpu64.{py,sh} .
source environment.sh 21
(cd src/21 && python -m pytest -q --disable-warnings tests/v1/simple_kv_offload/test_scheduler.py -k waits_for_confirmed_block)
(cd src/21 && python -m pytest -q --disable-warnings tests/v1/simple_kv_offload/test_scheduler.py)
bash cpu64.sh
```

The replay binds each version of the store selector's caller to the same fixtures and changes their block size to 64 in memory. Drop two warm-ups and take the median of each arm's twelve per-step means. Calculate change from the unrounded medians. Compare the GPU IDs, CPU IDs and store event after every step.

## Qwen3-0.6B HTTP

Use Qwen/Qwen3-0.6B at c1899de289a04d12100db370d81485cdf75e47ca, BF16. Give each run one exclusive GPU, an isolated network namespace and a fresh output directory. Run the four combinations of N=256 or 512 and REVERSE=0 or 1 on separate GPU and CPU sets. GPU labels below serve only to identify results. Use an appropriate local CPU mask for each GPU.

```bash
cd /bench
cp /artifact/qwen/{environment.sh,serve.sh,series.py,bench.py,probes.py} .
source environment.sh main
mkdir -p results
python -u series.py "results/g$GPU-$N" "$N" "$REVERSE"
```

Each series starts four fresh `vllm serve` processes in main/patch/patch/main order or the reverse. The server command is in `serve.sh`. The client calls the installed `vllm bench serve` entry function with a fresh argument parse per wave. It reuses the Python client process for five waves per server. The first two waves warm up. Equivalent CLI for a timed wave follows. Use salts 6310–6314 for launches 0 and 1, and 6320–6324 for launches 2 and 3. The per-server cache probes in probes.py precede warm-up.

```bash
python -m vllm.entrypoints.cli.main bench serve --model /bench/model --host 127.0.0.1 --port 18771 \
  --backend openai --dataset-name random --random-input-len 128 --random-output-len 384 \
  --num-prompts "$N" --max-concurrency "$N" --temperature 0 --ignore-eos --seed 6310 \
  --extra-body "{\"cache_salt\":\"round-$SALT\"}" --ready-check-timeout-sec 0 \
  --disable-tqdm --metric-percentiles 95,99 --save-result --result-filename "wave-$SALT.json"
```

Collect all four series under results in one directory and run audit.py there. Pair on GPU, start pair and salt. The throughput denominator is the official timed interval. Linux schedstat samples bracket the entire client invocation and cover the engine's main thread only. They include time outside that interval and are not a CPU profile of the selector.

## GLM-5.4 NVFP4 within-process comparison

Use eight idle B300s in two TP4 groups. Adapt the taskset CPU masks to your machine. The scripts expect the model under /bench/model, locally stored GLM-5.4 NVFP4 weights in text-only mode. This run tests a nondefault single-group layout. The switch hook checks both source hashes and swaps methods only on successful resets.

```bash
cd /bench
cp /artifact/glm/{client.py,duo.py,run.sh,serve.sh,environment.sh} .
mkdir -p observe
cp /artifact/glm/switch.py observe/sitecustomize.py
source environment.sh main
python -u duo.py waves single --attention-backend FLASHMLA_SPARSE --moe-backend cutlass >waves.log 2>&1 &
server=$!
until test -e waves/ready; do kill -0 "$server" || exit 1; sleep 2; done
bash run.sh retest
wait "$server"
```

The archived GLM analysis keeps all measured waves, including spikes. Both placements of one prompt seed stay together when bootstrapping. The raw performance and probe data are for checking aggregate metrics and output IDs. No raw KV tensors are included.
