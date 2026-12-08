# MCoT-SVD Router

MCoT-SVD Router is a training-free method for adaptive backbone selection and demonstration retrieval in multimodal question answering. It uses a shared host interface. Offline, it builds a model correctness matrix over semantic anchor questions and applies truncated singular value decomposition (SVD) to construct a capability space. At inference time, it uses a question profile to route the query to a backbone in a fixed model pool, retrieve in-context demonstrations, or do both.

The main evaluation uses 200 held-out questions each from MathVista and ScienceQA. It compares four settings across four hosts: DirectQA, standard chain-of-thought (CoT), CoT with self-consistency (CoT-SC), and Cantor.

| Setting | Backbone selection | Demonstration retrieval |
| --- | --- | --- |
| Base | Fixed | Off |
| R | Routed | Off |
| S | Fixed | On |
| J | Routed | On |

Each dataset–host combination has one recorded run. The main results table reports accuracy, the valid response rate, API usage and cost, and paired comparisons at the question level.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/offline/` | Data loading, semantic anchor selection, capability-space construction, and demonstration library construction |
| `src/online/` | Question profiling, backbone routing, demonstration retrieval, and host adapters |
| `src/experiments/` and `src/evaluation/` | Experiment execution, per-question records, and metrics |
| `scripts/` | Experiment launchers, baselines, ablations, deployment checks, and result aggregation |
| `tests/` | Tests for the implementation |

- [Cantor baselines and demonstration scoring ablations](scripts/cantor_baselines.py)
- [Asynchronous probing and probe gating](scripts/async_gated_probe.py)
- [Sparse SVD matrix completion](scripts/analysis/sparse_svd_completion.py)

## Rebuild the main results table

The local experiment archive, `MCoT-SVD-Router_experiment_20261206.zip`, contains the datasets, fixed data splits, offline matrices, demonstration libraries, and saved runs. Extract it and run the following commands from the extracted `MCoT-SVD-Router/` directory with Python 3.12. The script rebuilds the main table from saved per-question judgments without calling any model APIs.

```bash
python -m pip install numpy
python scripts/build_formal_main_table_v5.py
```

The script reads DirectQA and Cantor results from `outputs/formal/formal_v5_fix_20261023/` and standard CoT and CoT-SC results from `outputs/formal/formal_cot_main_v1_20261026/`. It writes the table to `outputs/tables/` in Markdown, JSON, and LaTeX formats.

Per-question records for the 200-question ablations, analyses, A01/A02 comparisons, and Cantor baselines are stored in their respective run directories under `outputs/formal/`. For earlier runs, see `run_manifest.json` for the source file hashes recorded at run time.

## Run the experiments

Install the dependencies and inspect the experiment runner's options:

```bash
python -m pip install numpy pillow openai python-dotenv tqdm
python scripts/run_phase2.py --help
```

Put the credentials for the providers you use in a local `.env` file. The project reads `QWEN_API_KEY`, `GLM_API_KEY`, `SILICONFLOW_API_KEY`, `DEEPSEEK_API_KEY`, and `MOONSHOT_API_KEY`. Building the CLIP features from scratch also requires PyTorch and Transformers.

`scripts/run_formal_v5_parallel.py` launches the DirectQA and Cantor experiments. `scripts/run_formal_cot_main_parallel.py` launches the standard CoT and CoT-SC experiments. Both support `--dry-run` to check the inputs and output directories and print the run commands. The default output directories are the same ones used by the archived runs. To rerun an experiment, work in a separate copy with empty output directories or invoke `scripts/run_phase2.py` with a fresh `--out-dir`.

The `image_path` values in the archived question files point to the original machine. When running on another machine, update those values in your working copy to point to the extracted images.

## Datasets

- MathVista uses `MathVista_data/mathvista_problems.json` and `MathVista_data/MathVista_image/`. [Official dataset card](https://huggingface.co/datasets/AI4Math/MathVista)
- ScienceQA uses `ScienceQAdata/new_problem.json` and `ScienceQAdata/test/`. [Official repository](https://github.com/lupantech/ScienceQA) · [Data license](https://github.com/lupantech/ScienceQA/blob/main/LICENSE-DATA)

The datasets follow their respective license terms. MathVista draws questions and images from multiple sources, and the original materials are subject to the terms of those sources.
