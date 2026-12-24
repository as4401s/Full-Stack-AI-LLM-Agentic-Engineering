# Full-Stack AI, LLM & Agentic Engineering

Code for the **Full-Stack AI, LLM & Agentic Engineering** video course by WhiskerBrief. The course shows how to build a complete AI application from start to finish: one that understands questions, looks up the right information, uses tools, takes actions and keeps working for real users. It starts with the Python skills every AI project needs, then follows one guided project, **CareDesk**, an assistant for a fictional hospital, built only on invented data (nothing here is medical advice).

Each video has one folder, `part-NN-<topic>/`, with:

- `README.md` - the learning goal, a map of the files, exact commands, expected output and honest notes;
- `code/` - the runnable scripts and tests, with plain-language headers, step-by-step comments and docstrings;
- `data/` - small synthetic inputs and the real saved outputs of the recorded run.

Only code lives here: no slides, animations, images or videos.

## Parts

| # | Video | Code | Article |
|---|---|---|---|
| 0 | Maths foundations (video link added when published) | [part-00-maths-foundations](part-00-maths-foundations) | Video chapter; the article series starts at lesson 1 |
| 1 | [Python engineering for AI](https://youtu.be/JeNuAwheIJ8) | [part-01-python-engineering-for-ai](part-01-python-engineering-for-ai) | [Medium article](https://arjun-sarkar786.medium.com/1-full-stack-ai-llm-agentic-engineering-python-engineering-for-ai-662ed14f7f79) |
| 2 | [Deep learning refresher with PyTorch](https://youtu.be/vaJwCRNTbYA) | [part-02-deep-learning-refresher](part-02-deep-learning-refresher) | [Medium article](https://arjun-sarkar786.medium.com/2-full-stack-ai-llm-agentic-engineering-deep-learning-refresher-with-pytorch-a0062204d29f) |
| 3 | [Language modelling basics](https://youtu.be/v-gbSOzfej0) | [part-03-language-modelling-basics](part-03-language-modelling-basics) | [Medium article](https://arjun-sarkar786.medium.com/3-full-stack-ai-llm-agentic-engineering-language-modelling-basics-5781fd613b61) |
| 4 | [Tokenization](https://youtu.be/dmN9xJlbkTs) | [part-04-tokenization](part-04-tokenization) | [Medium article](https://arjun-sarkar786.medium.com/4-full-stack-ai-llm-agentic-engineering-tokenization-aa6f8fcb67b0) |
| 5 | [Embeddings and positions](https://youtu.be/YqaJ7hIbpWE) | [part-05-embeddings-and-positions](part-05-embeddings-and-positions) | [Medium article](https://arjun-sarkar786.medium.com/5-full-stack-ai-llm-agentic-engineering-embeddings-and-positions-ef2871b4d2e7) |
| 6 | [Attention, step by step](https://youtu.be/NGAfnU2Qmrg) | [part-06-attention-step-by-step](part-06-attention-step-by-step) | [Medium article](https://arjun-sarkar786.medium.com/6-full-stack-ai-llm-agentic-engineering-attention-step-by-step-d8cc3f953f5e) |
| 7 | The Transformer block and modern architectures | [part-07-transformer-block-and-modern-architectures](part-07-transformer-block-and-modern-architectures) | Medium article: link added when published |
| 8 | Inference mechanics | [part-08-inference-mechanics](part-08-inference-mechanics) | Medium article: link added when published |
| 9 | The pretraining data pipeline | [part-09-the-pretraining-data-pipeline](part-09-the-pretraining-data-pipeline) | Medium article: link added when published |
| 10 | Write and pretrain a GPT | [part-10-write-and-pretrain-a-gpt](part-10-write-and-pretrain-a-gpt) | Medium article: link added when published |
| 11 | From base model to assistant | [part-11-from-base-model-to-assistant](part-11-from-base-model-to-assistant) | Medium article: link added when published |
| 12 | Evaluating language models | [part-12-evaluating-language-models](part-12-evaluating-language-models) | Medium article: link added when published |
| 13 | The model landscape and how to choose | [part-13-model-landscape-and-choosing](part-13-model-landscape-and-choosing) | Medium article: link added when published |

More folders are added as each video is released.

## How the code is run

Everything runs for free. Code runs on a laptop first, then on free Google Colab where a GPU helps. Steps that need rented GPUs or paid services are shown as code and are marked in their README ("shown, not run") so anyone with a capable GPU or a cloud account can run them. Secrets never go into this repository: copy `.env.example` to `.env` and keep your own keys there.

## Prerequisites

Basic coding skills and a little familiarity with machine learning. Every important idea is introduced before it is used.
