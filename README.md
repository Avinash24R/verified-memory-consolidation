# Verified Memory Consolidation for Continually Learning LLM Agents

Research implementation for investigating whether an LLM agent can consolidate new information into durable memory without introducing stale, contradictory, or over-generalized knowledge.

The central method keeps an append-only episode log and proposes short notes. A verification gate decides whether each note is acceptable before it enters active memory.

## Research problem

A continually learning LLM agent is exposed to observations over a long stream. Repeatedly rewriting memory can create **memory degradation**:

- old facts may remain after facts change;
- conflicting facts may be merged into one memory;
- examples may be generalized into incorrect rules;
- partially learned rules may be stored as complete rules;
- retrieval may select an incorrect or irrelevant memory.

This repository compares three strategies:

1. **Raw episodic memory:** retain the original observations.
2. **Naive consolidation:** periodically ask an LLM to rewrite observations into notes without verification.
3. **Verified consolidation:** accept, reject, supersede, or prune notes using provenance and replay tests.

## Experimental tasks

### Task A: evolving facts

Facts change over time. For example:

```text
Ava's city is Paris.
Ava's city is now Rome.
Ava's city is now Oslo.
```

The agent must answer with the latest value. This task tests stale facts and conflicting updates.

### Task B: reusable rules

An episode demonstrates a hidden string transformation:

```text
Rule ZEB: 'cat' -> 'ct'
Rule ZEB: 'dog' -> 'dg'
```

The agent must infer the rule and apply it to a fresh string. This task tests incorrect and over-general abstractions.

Both tasks are synthetic and deterministic. The stream length, random seed, and order seed control the generated data. Every 5 episodes, by default, the agent answers an in-stream query. At the end, it answers 40 held-out queries.

## Experimental conditions

| ID | Memory available | Purpose |
|---|---|---|
| C0_none | No memory | Lower bound |
| C1_episodic | Raw episodes | Episodic-memory baseline |
| C2_naive | Ungated notes | Naive consolidation / failing condition |
| C5_naive_ep | Ungated notes + episodes | Distinguishes verification from episode fallback |
| C3_gated | Verified notes + episodes | Proposed method |
| C4a–C4f | C3 with one mechanism removed | Ablation experiments |
| C6_gated_noep | Verified notes only | Tests the value of episode fallback |

## Hypotheses

- **H1 — Problem exists:** As stream length grows, C2 naive consolidation should become less accurate than C1 episodic memory, with a widening C1–C2 gap.
- **H2 — Solution works:** C3 gated consolidation should match or exceed C1 at each stream length and outperform C2 significantly.
- **H3 — Mechanism works:** C3 should reject more harmful candidates than it accepts. Rejected notes should have a substantially higher error rate than accepted notes.
- **H4 — Memory transfers:** Memory built by one model should remain useful to another model. Verified notes should transfer better than naive notes.
- **H5 — Cost is acceptable:** C3 should use less than approximately 2× the tokens of C2.

## Verification gate

C3 applies these checks to every proposed note:

1. **Duplicate detection** — reject notes almost identical to active notes.
2. **Provenance** — require cited episodes that are semantically related to the note.
3. **Contradiction detection** — compare against active notes and supersede or reject conflicting evidence.
4. **Faithfulness replay** — use the candidate note alone to answer probes associated with cited episodes.
5. **Regression replay** — compare related probe performance with and without the candidate note.
6. **Utility pruning** — retire notes that are frequently present when wrong answers occur.

Ablations in `C4a` through `C4f` remove replay, contradiction detection, provenance, faithfulness, regression, or pruning.

## Project structure

```text
run_experiment.py       Run the condition grid
analyze.py              Generate tables, hypothesis checks, and plots
transfer.py             Test H4 cross-model memory transfer
audit_export.py         Export notes for manual corruption audit
vmem/agent.py           Memory-agent lifecycle
vmem/gate.py            Verification gate
vmem/memory.py          Episode and note storage
vmem/tasks/facts.py     Evolving-fact task
vmem/tasks/rules.py     Reusable-rule task
vmem/conditions.py      C0–C6 condition definitions
vmem/mock_llm.py        Deterministic fake LLM for pipeline testing
```

## Setup

### Laptop

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

For an Ollama model:

```bash
ollama pull qwen2.5:1.5b
python run_experiment.py --backend ollama --model qwen2.5:1.5b --lengths 50 100 --out results/pilot
```

For a Hugging Face model:

```bash
python run_experiment.py --backend hf --model Qwen/Qwen2.5-3B-Instruct --lengths 50 100 --out results/pilot
```

### Google Colab

1. Open Colab and select **Runtime → Change runtime type → T4 GPU**.
2. Upload the project ZIP:

```python
from google.colab import files
uploaded = files.upload()
```

3. Extract the uploaded ZIP:

```python
import glob
import zipfile

zip_path = glob.glob('/content/*.zip')[0]
with zipfile.ZipFile(zip_path, 'r') as archive:
    archive.extractall('/content')
```

4. Enter the project directory:

```python
%cd /content/verified-memory
```

If the extracted folder has another name, replace `verified-memory` with the actual folder name.

5. Install dependencies:

```python
!pip install -r requirements.txt
```

6. Mount Drive so generated runs survive runtime disconnects:

```python
from google.colab import drive
drive.mount('/content/drive')
```

7. Run and analyze the experiment:

```python
!python run_experiment.py --lengths 50 100 --seeds 0 --out /content/drive/MyDrive/vmem/pilot
!python analyze.py --runs /content/drive/MyDrive/vmem/pilot/runs --out /content/drive/MyDrive/vmem/pilot/analysis
```

View the analysis:

```python
from IPython.display import Markdown

with open('/content/drive/MyDrive/vmem/pilot/analysis/summary.md') as file:
    display(Markdown(file.read()))
```

## Commands for the full experiment

### Pilot

```bash
python run_experiment.py --lengths 50 100 --seeds 0 --out results/pilot
python analyze.py --runs results/pilot/runs --out results/pilot/analysis
```

### Main H1, H2, and H5 experiment

```bash
python run_experiment.py --lengths 100 200 500 --seeds 0 1 2 --out results/main
python analyze.py --runs results/main/runs --out results/main/analysis
```

### Ablations

```bash
python run_experiment.py --lengths 200 --seeds 0 1 2 --conditions ablations --out results/main
python analyze.py --runs results/main/runs --out results/main/analysis
```

### Order sensitivity

```bash
python run_experiment.py --lengths 200 --seeds 0 --order_seeds 0 1 2 3 4 --conditions C1_episodic C2_naive C3_gated --out results/main
python analyze.py --runs results/main/runs --out results/main/analysis
```

### Cross-model transfer for H4

```bash
python run_experiment.py --model microsoft/Phi-3.5-mini-instruct --lengths 200 --seeds 0 1 2 --conditions C1_episodic C2_naive C3_gated --out results/main
python transfer.py --runs results/main/runs --out results/main --model microsoft/Phi-3.5-mini-instruct --lengths 200
python analyze.py --runs results/main/runs --transfer results/main/transfer --out results/main/analysis
```

### Manual corruption audit

```bash
python audit_export.py --runs results/main/runs --length 200 --n 100 --out results/main/audit.csv
python audit_export.py --score results/main/audit.csv
```

## Local demonstration result

The repository was run locally using the mock backend:

```bash
python -m pytest -q
python run_experiment.py --backend mock --lengths 40 100 --seeds 0 --out results/readme_demo
python analyze.py --runs results/readme_demo/runs --out results/readme_demo/analysis
```

Smoke-test result:

```text
2 passed in 2.61s
```

The mock run produced 20 JSON runs: two tasks, two lengths, and five main conditions.

> **Important:** The mock backend is for testing the code path only. Its numbers are not scientific evidence and must not be used as final research results.

### Final held-out accuracy

| Task | Length | C0 | C1 Episodic | C2 Naive | C5 Naive + EP | C3 Gated |
|---|---:|---:|---:|---:|---:|---:|
| Facts | 40 | 0.000 | 0.889 | 0.944 | 0.944 | 0.944 |
| Facts | 100 | 0.000 | 0.925 | 0.900 | 0.850 | **0.975** |
| Rules | 40 | 0.100 | **1.000** | 0.925 | 0.975 | 0.950 |
| Rules | 100 | 0.075 | 0.925 | 0.950 | 0.950 | 0.950 |

### Multi-version fact accuracy

At length 100, C3 reached 1.000 accuracy on conflict-prone facts, while C1 reached 0.857 and C2 reached 0.786.

### Gate effectiveness in the mock run

| Task | Rejected-error rate | Accepted-error rate | Statistical test |
|---|---:|---:|---:|
| Facts | 19/19 = 1.000 | 0/104 = 0.000 | p = 1.394e-28 |
| Rules | 15/16 = 0.938 | 0/12 = 0.000 | p = 8.546e-07 |

This result supports the gate-mechanism test in the synthetic mock implementation, but it does not establish H3 for real LLM behavior.

### Mock hypothesis status

| Hypothesis | Result |
|---|---|
| H1 | Not supported: the shortest facts gap was 0.000 and the rules gap did not widen consistently |
| H2 | Facts: supported; C3 beat C1 and C2. Rules: not supported; C3 matched C1/C2 at length 100 |
| H3 | Supported: rejected mock candidates had much higher error rates than accepted candidates |
| H4 | Not run: cross-model transfer requires two real model configurations |
| H5 | Not supported: C3/C2 token ratios were 13.83 for facts and 2.89 for rules |

The output files are available at:

```text
results/readme_demo/runs/
results/readme_demo/analysis/summary.md
results/readme_demo/analysis/figures/
```

## Interpreting the results

For a valid scientific conclusion, run the experiment with real HF or Ollama models, multiple seeds, both tasks, the planned stream lengths, and the full main-condition grid. Additional requirements are:

- report mean and standard deviation across seeds;
- test paired results with the provided McNemar analysis;
- run at least the pilot, main, and ablation stages;
- manually label a corruption sample and validate the note-classification heuristic;
- complete H4 with real writer and reader models;
- report token cost and accuracy trade-offs;
- consider the same streams under multiple order seeds;
- distinguish pipeline correctness from model-quality evidence.
