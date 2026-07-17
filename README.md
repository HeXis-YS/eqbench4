# EQ-Bench 4

Production evaluation harness for EQ-Bench 4.

## Install

```bash
uv sync
```

Copy `config.yaml.example` to `config.yaml` and fill in the model credentials you want to use. CLI model arguments are looked up in `model_creds`.

## Run

```bash
uv run python eqbench4.py \
  --evaluated-model moonshotai/kimi-k2.6 \
  --persona-models google/gemini-3.1-pro-preview \
  --pairwise-judges google/gemini-3.1-pro-preview,openai/gpt-5.5,claude-opus-4-6 \
  --pointwise-judges claude-opus-4-8 \
  --turns 8 \
  --parallel 500 \
  --dataset src/eqbench/datasets/test.json \
  --out results/r1.json
```

Pointwise scoring is enabled by default. Use `--disable-pointwise-scoring` for conversation generation without pointwise judging.

Persona, pointwise judge, and pairwise judge ensembles default to `split`. The default run ID is `1`, with `--turns 8` and `--scenarios 120`.

Pairwise ELO reads comparison candidates from `--results-dir`; when omitted, it uses the parent directory of `--out`.

The bundled canonical dataset is `src/eqbench/datasets/test.json`.

## Export results to the website

Refresh the [EQ-Bench site](https://github.com/EQ-bench) leaderboard from your `results/`:

```bash
uv run python export_to_site.py --site-dir /path/to/EQ-bench-site
```

That's it — it reads `results/elo_results.json` + the `r*.json` run files, regenerates
`results/judge_bias_report.json`, and writes the leaderboard data, transcripts, personas,
and judge robustness data into the site repo (ready to commit).

Notes:

- Run with **`uv run`** so the in-repo `eqbench` package is the one imported.
- `--site-dir` is the only argument you usually need; everything else defaults to the paths
  above (`--results-dir results`, the bundled dataset and rubric files).
- Use `--skip-judge-bias` if you want to reuse an existing judge robustness report.
