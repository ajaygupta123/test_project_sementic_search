# test_project

## Setup

```bash
# Activate the conda environment
conda activate ./env

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and add your OpenAI API key:

```bash
cp .env.example .env
# Edit .env with your actual key
```

## Running Tests

```bash
conda activate ./env
pytest -v
```
