<h1 align="center">Welcome to <a href="https://alex-snd.github.io/TRecover">Text Recovery Project</a> 👋</h1>
<p align="center">
  A character-level Transformer that reads meaningful English text from per-position sets of candidate letters, the
  setting of the <a href="https://en.wikipedia.org/wiki/Running_key_cipher">Running Key Cipher</a>, with support for
  collaborative training across the Internet.
</p>

![Preview Animation](https://github.com/alex-snd/TRecover/blob/assets/preview_animation.gif?raw=true)

<p align="center">
  <a href="https://huggingface.co/spaces/alex-snd/TRecover">
    <img src="https://img.shields.io/badge/demo-%F0%9F%A4%97%20Hugging%20Face-blue?color=%2348466D" alt="Hugging Face demo"/>
  </a>
  <a href="https://colab.research.google.com/github/alex-snd/TRecover/blob/master/notebooks/TRecover-train-alone.ipynb">
    <img src="https://img.shields.io/badge/open%20in-Colab-blue?color=%2348466D" alt="Open In Colab"/>
  </a>
  <a href="https://alex-snd.github.io/TRecover">
    <img src="https://img.shields.io/badge/docs-MkDocs-blue.svg?color=%2348466D" alt="MkDocs link"/>
  </a>
  <img src="https://img.shields.io/badge/python-3.8%2B-blue.svg?color=%2348466D" alt="Python version"/>
  <a href="https://badge.fury.io/py/trecover">
    <img src="https://img.shields.io/pypi/v/trecover?color=%2348466D" alt="PyPI version"/>
  </a>
  <img src="https://img.shields.io/badge/status-completed-blue.svg?color=%2348466D" alt="Project status: completed"/>
  <a href="https://github.com/alex-snd/TRecover/blob/master/LICENSE">
    <img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg?color=%2348466D" alt="License Apache 2.0"/>
  </a>
</p>

## 🚀 Objective

The main goal of the project is to study whether a character-level Transformer can reconstruct meaningful English
plaintext from noisy candidate columns compiled in a
[Running Key Cipher](https://en.wikipedia.org/wiki/Running_key_cipher) setup. Each column is a set of letters that are
possible at a given position, and the model has to pick the most plausible sequence using the context. The theoretical
formulation of the problem is described in the [documentation](https://alex-snd.github.io/TRecover/).

The second, more playful 😅 goal is to see whether a sufficiently large model can use the context of a sentence to
resolve positions with very high ambiguity, as in the example below.

Let there be an original sentence:

> Hello, my name is ***Zendaya*** Maree Stoermer Coleman but you can just call me ***Zendaya***.

Suppose the columns are compiled so that the last seven positions contain 10 to 13 possible letters each (high noise),
while all the preceding positions contain only 2 to 5 (low noise). The last seven characters are much harder to
disambiguate locally, but the context of the sentence suggests that this is the name ***Zendaya***. The goal is a
model that can read this last word correctly.

## 🧠 How it works

- **Task.** Given a list of columns (a set of candidate letters for each position), the model restores the most
  plausible English text. It does not recover the secret key and does not decrypt arbitrary ciphertext.
- **Input.** The API and the model accept ready-made columns. Each column is encoded as a vector of 26 values, one per
  letter of the English alphabet.
- **Output.** Several candidate texts ranked by total probability. The beam width is configurable.
- **Demo mode.** If you enter plain text in the demo, the app first generates artificial noisy columns from it and then
  restores the text. In the real mode you pass your own columns.

## 🏗️ Architecture

The repository covers the whole pipeline, from data preparation and training to an inference service:

* **Model and loss.** A character-level encoder–decoder Transformer in PyTorch with positional encoding that predicts
  the next letter step by step. Trained with cross-entropy plus an additional penalty for predicting letters outside
  the candidate set of a position.
* **Constrained beam search.** A custom decoder with a mask that restricts generation at each step to the letters
  available in the current column. Hypotheses are ranked by total probability.
* **Data pipeline.** WikiText and WikiQA cleaned of everything except English letters. Columns are generated on the
  fly: the correct letter is placed into the set together with random distracting letters, and the noise level is
  configurable.
* **Collaborative training.** PyTorch Lightning integrated with [Hivemind](https://github.com/learning-at-home/hivemind)
  for decentralized training over the Internet (see [Train](#-train)).
* **Inference service.** An asynchronous API on FastAPI and Celery (RabbitMQ as the broker, Redis as the result
  backend) with a Streamlit dashboard. Provided as an all-in-one and as a separate scalable Docker Compose setup.
* **Package and release.** An installable Python package with the `trecover` CLI, published on PyPI. GitHub Actions
  workflows for documentation, PyPI releases, Docker images and syncing with Hugging Face.

### 🛠️ Tech stack

* **ML and training:** Python, PyTorch, PyTorch Lightning, Hivemind, NumPy, Weights & Biases, MLflow
* **Backend and UI:** FastAPI, Celery, RabbitMQ, Redis, Streamlit
* **Infrastructure and tooling:** Docker, Docker Compose, GitHub Actions, PyPI, MkDocs, Hugging Face Spaces

## 👀 Demo

* 🤗 Hugging Face

  You can play with a pre-trained model hosted [here](https://huggingface.co/spaces/alex-snd/TRecover).
  The Space may be asleep after a period of inactivity, so the first load can take a minute.

  <img align="center" src="https://github.com/alex-snd/TRecover/blob/assets/dashboard_demo.gif?raw=true"/>

* 🐳 Docker Compose

    * Pull from Docker Hub:
      ```shell
      docker-compose -f docker/compose/scalable-service.yml up
      ```
    * Build from source:
      ```shell
      trecover download artifacts
      docker-compose -f docker/compose/scalable-service-build.yml up
      ```

* 💻 Local (requires Docker)

    * Download the pretrained model:
      ```shell
      trecover download artifacts
      ```
    * Launch the service:
      ```shell
      trecover up
      ```

The dashboard accepts either plain text (to generate test columns) or noisy columns directly, with a selectable beam
width. See the [documentation](https://alex-snd.github.io/TRecover) for details on the API and Celery.

## 📌 Project status

**Completed.** This is a finished research and engineering project, released on [PyPI](https://pypi.org/project/trecover/)
and documented on the [project website](https://alex-snd.github.io/TRecover). It is no longer under active
development. Dependencies are pinned to the versions used during development (PyTorch, PyTorch Lightning, Hivemind),
so use the pinned versions to reproduce the results.

## ⚙ Installation

TRecover requires Python 3.8 or higher and supports both Windows and Linux platforms. You can install it from PyPI:

```shell
pip install trecover
```

or from source:

1. Clone the repository:
```shell
git clone https://github.com/alex-snd/TRecover.git && cd TRecover
```
2. Create a virtual environment:
    * Windows:
    ```shell
    python -m venv venv
    ```
    * Linux:
    ```shell
    python3 -m venv venv
    ```
3. Activate the virtual environment:
    * Windows:
    ```shell
    venv\Scripts\activate.bat
    ```
    * Linux:
    ```shell
    source venv/bin/activate
    ```
4. Install the package inside this virtual environment:
    * Just to run the demo:
    ```shell
    pip install -e ".[demo]"
    ```
    * To train the Transformer:
    ```shell
    pip install -e ".[train]"
    ```
    * For development and training:
    ```shell
    pip install -e ".[dev]"
    ```
5. Initialize the project's environment:
   ```shell
   trecover init
   ```
   For more options use:
   ```shell
   trecover init --help
   ```

## 🗃️ Data

The [WikiText](https://huggingface.co/datasets/Salesforce/wikitext) and [WikiQA](https://huggingface.co/datasets/microsoft/wiki_qa)
datasets were used to train the model, from which all characters except English letters were removed.

You can download the cleaned dataset:
```shell
trecover download data
```

## 💪 Train

To quickly start training the model, open the
[Jupyter Notebook](https://colab.research.google.com/github/alex-snd/TRecover/blob/master/notebooks/TRecover-train-alone.ipynb).

* 🕸️ Collaborative

  Training can be distributed across independent peers over the Internet using Hivemind and PyTorch Lightning. Peers
  find each other through a DHT and take one of the following roles: trainer, client-mode participant, or auxiliary
  peer (helps with synchronization and averaging). The setup supports a target global batch size, compression of
  exchanged data, state backups and monitoring. Peers can join from their own machines or from Kaggle/Colab.

  A step-by-step guide is available in the [documentation](https://alex-snd.github.io/TRecover).

* 💻 Local

  After the dataset is loaded, you can start training the model:
  ```shell
  trecover train local \
  --project-name {project_name} \
  --exp-mark {exp_mark} \
  --train-dataset-size {train_dataset_size} \
  --val-dataset-size {val_dataset_size} \
  --vis-dataset-size {vis_dataset_size} \
  --test-dataset-size {test_dataset_size} \
  --batch-size {batch_size} \
  --n-workers {n_workers} \
  --min-noise {min_noise} \
  --max-noise {max_noise} \
  --lr {lr} \
  --n-epochs {n_epochs} \
  --epoch-seek {epoch_seek} \
  --accumulation-step {accumulation_step} \
  --penalty-coefficient {penalty_coefficient} \
  --pe-max-len {pe_max_len} \
  --n-layers {n_layers} \
  --d-model {d_model} \
  --n-heads {n_heads} \
  --d-ff {d_ff} \
  --dropout {dropout}
  ```
  Local training includes validation, testing and experiment logging via W&B or MLflow.
  For more information use `trecover train local --help`.

## ⚠️ Limitations

- The model works only with the 26 letters of the English alphabet. Case, digits and punctuation are removed.
- It restores text from candidate columns. It does not decrypt arbitrary ciphertext and does not recover the key.
- The project is experimental and research-oriented. It is not intended for production use.
- The demo mode generates artificial columns from the entered text and is meant for illustration.

## 👏 Show your support

Please don't hesitate to ⭐️ this repository if you find it cool!

## 📜 License

Copyright © 2022 [Alexander Shulga](https://www.linkedin.com/in/alex-snd).<br />
This project is [Apache 2.0](https://github.com/alex-snd/TRecover/blob/master/LICENSE) licensed.
