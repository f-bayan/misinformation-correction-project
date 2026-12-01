# Misinformation Correction with Small Open-Weight LLMs

This repository contains the code of my master's thesis, *The Impact of Knowledge Injection on Misinformation Correction: A Cross-Domain Evaluation of Small Open-Weight LLMs*, written for the MSc in Information Science at the University of Groningen (2026) under the supervision of Tommaso Caselli.

## About the project

Misinformation continues to affect people even after it has been corrected, and writing good corrections by hand is expensive and time-consuming. In this thesis, we investigate how well small, open-weight, instruction-tuned LLMs can write corrections for false claims using only prompting and without any correction-labelled training data.

We used false claims from two high-stakes domains, public health (PubHealth) and climate change (Climate-FEVER). For each claim, corrections were generated with two strategies from cognitive psychology, namely Alternative Explanation and Truth Sandwich. This was done in two conditions. In the zero-shot condition, the model relies only on its own knowledge, and in the knowledge injection condition, the model is given the gold fact-checking evidence from the dataset in the prompt.

The corrections were then evaluated with a set of automatic metrics, including ROUGE, BERTScore, JudgeLM, an NLI-based stance detector, readability scores and linguistic profiling. We also used context attribution (MIRAGE) to see how much each correction depends on the injected evidence, and we performed a small human evaluation with Best-Worst Scaling.

## Models

The corrections were generated with the instruction-tuned versions of LLaMA 3.1-8B, LLaMA 3.2-3B, Qwen2.5-7B, Qwen2.5-3B, Qwen3-4B (with and without thinking), OLMo3-7B and Mistral-7B.

## Repository structure

| Folder | Contents |
|---|---|
| `generation/` | Scripts that generate the corrections for each model and condition (`run_zeroshot_*.py` and `run_ki_*.py`). The `slurm/` folder contains the job files used on the Hábrók cluster. |
| `cleanup/` | Scripts that clean the raw model outputs, remove refusals and recover broken JSON. |
| `analysis/` | ROUGE and BERTScore, data preparation for JudgeLM, stance detection, readability, linguistic profiling, hallucination analysis and paired statistical tests. |
| `mirage/` | Context attribution with MIRAGE and the CTI score, with one configuration file for each model and strategy. |
| `human_evaluation/` | The script that builds the Best-Worst Scaling annotation form, and the form itself. |
| `utils/` | Helper scripts, for example for collecting all corrections in one file or sampling low JudgeLM scores. |

## Setup

All experiments were run on an NVIDIA A100 GPU on the Hábrók cluster of the University of Groningen. The required packages can be installed with:

```
pip install -r misinformation-correction-project/requirements.txt
```

The MIRAGE experiments need a separate environment, because they depend on a specific version of Inseq. These requirements are listed in `misinformation-correction-project/mirage/requirements.txt`.

The scripts read their paths from three environment variables. When these are not set, the folder from which the script is run is used.

| Variable | Meaning |
|---|---|
| `PROJECT_ROOT` | Folder with the data (`data/`) and all outputs (`models/`, `outputs/` and others) |
| `WORK_DIR` | Folder with the Hugging Face cache (`hf_cache/`) and the virtual environment (`venv/`) |
| `CODE_DIR` | Folder with this code |

For example:

```
export PROJECT_ROOT=/path/to/project
export WORK_DIR=/path/to/cache
export CODE_DIR=/path/to/misinformation-correction-project
```

## Data

The datasets are not included in this repository. We used the claims labelled as false in the validation split of PubHealth (Kotonya and Toni, 2020) and the claims labelled REFUTES in Climate-FEVER (Diggelmann et al., 2020). The generation scripts expect these files in the `data/` folder as `Pubhealth_dev_false_filtered.tsv` and `climate_fever_false.jsonl`.

## Running the pipeline

1. Generate the corrections, for example with `python generation/run_zeroshot.py alternative_explanation`, or by submitting the matching job file in `generation/slurm/`.
2. Clean the outputs with `cleanup/cleanup_zeroshot.py` or `cleanup/cleanup_ki.py`, with the model name as argument.
3. Compute the metrics with the scripts in `analysis/` and the attribution scores with the scripts in `mirage/`.
4. Build the human evaluation form with `human_evaluation/build_bws_form_v3.py`.

## Note

This is the code as it was used for the thesis. The work is now being extended into a paper with more models and an updated evaluation, and the code for the paper will be released together with it.

## License

This project is released under the MIT License. See `LICENSE` for details.
