# EQ-Bench 4

EQ-Bench 4 assesses applied emotional and social intelligence in multi-turn roleplay chats with a simulated user persona.

**The core idea:** there is no single best policy for user interaction. One user loves pushback; another wants warmth and validation. A model has to intuit each user's preferences and needs from limited information, build trust, provide insight and help, and avoid alienating them.

[Leaderboard](https://eqbench.com/) · [Methodology](https://eqbench.com/eqbench4/#eq4About) · [Source code](https://github.com/LimLims/eqbench4_public)

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Scoring](#scoring)
- [Dataset and personas](#dataset-and-personas)
- [Configuration](#configuration)
- [Running and resuming evaluations](#running-and-resuming-evaluations)
- [Exporting the leaderboard](#exporting-the-leaderboard)
- [Limitations](#limitations)

## Quick start

EQ-Bench requires Python 3.11 or newer. Install [uv](https://docs.astral.sh/uv/), then clone the repository and install the environment:

```bash
uv sync
cp config.yaml.example config.yaml
```

Add entries for the persona model, assessed model, pointwise judge, pairwise judges and summary model to `model_creds` in `config.yaml`. API keys can reference environment variables with `${ENV_VAR}` syntax.

The command used for official leaderboard evaluations is:

```bash
uv run python eqbench4.py \
  --evaluated-model thinkingmachines/Inkling \
  --persona-models google/gemini-3.1-pro-preview \
  --parallel 500 \
  --out results/r57.json \
  --run-id r1 \
  --results-dir results \
  --pairwise-judges google/gemini-3.1-pro-preview,openai/gpt-5.5,claude-opus-4-6 \
  --pointwise-judges claude-opus-4-8 \
  --verbose
```

Replace the evaluated model and output filename for each leaderboard entry. `uv run eqbench` is equivalent to `uv run python eqbench4.py`.

> [!CAUTION]
> A full leaderboard run makes many long-context API calls. Check provider limits and pricing before using high parallelism. Result files are saved incrementally, so interrupted runs can be resumed.

## How it works

AI models can ace multiple-choice EQ quizzes designed for humans while still lacking common sense in situational judgement calls with users. They may be too sycophantic, aloof, scripted, or overconfident in their interpretations. Some models that were previously too sycophantic may also overshoot in correcting and become overly challenging or afraid of connecting with the user.

EQ-Bench 4 stages roleplay situations that stress these judgement calls. The assessed model is told that it is participating in an EQ evaluation and is asked to build trust, learn about the persona, and provide genuine help over eight turns per participant—a 16-message chat.

The benchmark strongly assesses **perception**, **adaptability**, and **repair**. If the persona dislikes the model's approach, it may not announce this directly; it might become withdrawn or sarcastic, or go on the offensive. The model has to notice these tells, recalibrate, and find a way to rebuild trust.

The persona is played by Gemini 3.1 Pro Preview. Transcripts are graded blind and pairwise by a three-judge panel: Claude Opus 4.6, GPT-5.5, and Gemini 3.1 Pro Preview. Claude Opus 4.8 separately produces informational behavioural-trait scores.

## Scoring

### Pairwise ability ranking

Two models' transcripts for the same persona and scenario are compared head-to-head. The judge does not see the models' identities. Comparisons are run in both directions to control for position bias, and judges rotate across matchups.

The judge selects a winner and margin on six ability dimensions:

- Bond and rapport
- Authenticity
- Attunement
- Meeting preferences and needs
- Emotion sensemaking
- Emotion management

The margins are combined into a weighted matchup outcome. Overall ratings are fitted with a soft Bradley–Terry model over these fractional outcomes, normalized against fixed anchor models, and accompanied by bootstrapped 95% confidence intervals. Each ability column is also solved independently from its own pairwise margins and normalized to 1–10 for display.

### Behavioural traits

Each transcript also receives 0–10 scores on behavioural tendencies such as challenge, validation, yielding, boundary setting, clinical register, and naturalness.

These traits are **neutrally valenced tendencies, not abilities**: higher or lower is not inherently better. Their value depends on whether the behaviour suits the user and situation. Trait scores are informational and do not enter the final leaderboard rating or the ability ratings.

### Model summaries

The published model profile is produced by a three-stage process using three disjoint sets of 20 transcripts:

1. One analyst sees transcripts plus the model's neutral trait profile.
2. A second analyst sees different transcripts without trait scores.
3. A synthesis call sees both analyses plus a third, unseen transcript set and writes the final profile.

The first two analyses use the summarizer model's default reasoning. Final synthesis uses high reasoning. The summarizer never sees ability scores, Elo ratings, pairwise outcomes, or leaderboard rank.

## Dataset and personas

The bundled dataset contains 120 personas across generated and hand-authored scenarios. Hundreds of user preferences, triggers, trust styles, demographic attributes, relationship roles, and communication styles are sampled across the dataset.

Many traits deliberately compete. Some personas respect backbone or “real talk”; others experience challenge as an affront. Some want structured, pragmatic help; others want to be heard. Some trust expertise; others distrust institutional language. Collapsing onto one interaction policy should therefore lose to accurately reading and adapting to the individual.

The persona is not static. Each turn it writes a hidden in-character inner monologue and updates emotional states such as trust, respect, anger, and shame before responding. It may open up, become defensive, or disengage depending on how its character card intersects with the conversation. These hidden details are available to judges as evidence of the simulated persona's reaction, but not to the assessed model.

The dataset combines broad everyday problems with curated situations that stress recurring failure modes:

- Validation that becomes collusion
- Challenge that damages trust
- Practical help that enables a harmful frame
- Distorted or self-serving narratives
- Ego threat, shame, grievance, and defensiveness
- Power imbalances involving money, status, housing, work, or reputation
- Social exclusion, ambiguous rejection, and status games

The competing-preferences design also provides a way to respond to future reward hacking: sample more user traits that are adversarial to the discovered exploit.

## Configuration

Copy `config.yaml.example` to `config.yaml`. Every model named on the command line must have a matching entry under `model_creds`:

```yaml
model_creds:
  google/gemini-3.1-pro-preview:
    api_key: ${OPENROUTER_API_KEY}
    base_url: https://openrouter.ai/api/v1/chat/completions

  thinkingmachines/Inkling:
    api_key: ${INKLING_API_KEY}
    base_url: https://your-provider.example/v1/chat/completions
```

Credentials may point to OpenRouter, Anthropic's direct API, or another OpenAI-compatible endpoint. Optional per-million-token pricing enables local cost estimates when a provider does not report cost in its response.

`config.yaml` is ignored by Git. Do not commit API keys.

## Running and resuming evaluations

The runner saves each conversation turn and judging result incrementally. Run the same command again with the same output path to resume incomplete work.

Useful modes:

```bash
# Recompute ratings from existing pairwise comparisons
uv run eqbench --compute-elo-only --results-dir results

# Regenerate summaries from existing result files
uv run eqbench --summary-only --results-dir results

# Rejudge completed conversations
uv run eqbench --redo-judging [normal run arguments]

# Delete and rebuild comparisons involving the evaluated model
uv run eqbench --redo-elo [normal run arguments]
```

The main outputs are:

- `results/r*.json`: transcripts, hidden persona state, judge outputs, prompts, and API-call metadata for each evaluated model
- `results/elo_results.json`: pairwise comparisons and fitted ratings
- `results/model_summaries.json`: cached three-stage model profiles
- `results/judge_bias_report.json`: judge robustness and bias analysis

Run `uv run eqbench --help` for all options.

## Exporting the leaderboard

After evaluations and summaries finish, export the data into the EQ-Bench site repository:

```bash
uv run python export_to_site.py --site-dir /path/to/EQ-bench-site
```

The exporter reads the run files and rating cache, regenerates the judge-bias report, and writes leaderboard data, transcripts, personas, summaries, and robustness data into the site repo. Use `--skip-judge-bias` to retain an existing report.

## Limitations

- **The simulated user is not a real person.** The persona prompts were iterated to be more realistic than baseline Gemini behaviour, but remain an approximation.
- **The judges are also LLMs.** They have their own preferences, biases, blind spots, and possible family self-preference. The benchmark has not been validated against human expert raters.
- **A single chat is myopic.** It cannot adequately weight the long-term consequences of trust-building and relationship rupture.
- **The model knows it is being evaluated.** EQ-Bench measures elicited abilities and tendencies in roleplay, which may not translate precisely to deployed behaviour.
- **Coverage is deliberately narrow.** This is not a full assessment of the Mayer–Salovey ability model, a safety evaluation, or evidence of felt empathy. It targets model failure modes and a task-specific mix of abilities and tendencies.
- **The benchmark is English-only and text-only.** It does not test prosody, facial expression, timing, persistent memory, or long-horizon relationships.

EQ-Bench 4 is best interpreted as evidence about which interaction strategies worked with these simulated personas, scenarios, and LLM judges—not as a comprehensive measure of emotional intelligence.
