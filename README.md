# AWS Bedrock Evaluation Dataset Converter

Convert CSV files to JSONL format for use with AWS Bedrock model evaluations.

## Overview

This script transforms structured CSV data into the JSONL format required by AWS Bedrock's evaluation framework. It's designed for evaluating Large Language Models (LLMs) and Retrieval-Augmented Generation (RAG) systems.

### Create a Sample CSV

```bash
python evaluation-transform.py --create-sample
```

### Convert CSV to JSONL

```bash
python evaluation-transform.py input.csv output.jsonl
```

### System Prompt (optional)

Use --system-prompt to supply a txt file the contents of which are prepended to every prompt.

```bash
python evaluation-transform.py input.csv output.jsonl --system-prompt system.txt
```

### Usage

Required:
- csv_file (positional)
- output_file (positional)

Optional flags:
- --model-id            Default model identifier (overridden by model_identifier column)
- --kb-id               Default knowledge base identifier (overridden by knowledge_base_identifier column)
- --system-prompt       Path to a text file whose contents are prepended to each prompt
- --create-sample       Writes a sample CSV (no conversion performed)

### CSV Format Specification

### Required Columns

| Column | Description | Example |
|--------|-------------|---------|
| `prompt` | The question or instruction sent to the LLM (will have system prompt prepended if provided) | "What are the benefits of Amazon S3?" |
| `reference_response` | The ideal/ground truth answer | "Amazon S3 offers high durability..." |

### Optional Columns

| Column | Description | Example |
|--------|-------------|---------|
| `reference_context` | Text retrieved by your RAG system; if present it replaces KB retrieval during evaluation | "Amazon S3 provides 99.999999999% durability..." |
| `output_text` | Your model's pre-generated answer; omit to allow the evaluation to perform inference | "S3 provides several advantages..." |
| `retrieved_passage` | Passage actually retrieved by your RAG flow (only used when output_text present) | "Amazon S3 provides 99.999999999%..." |
| `retrieved_passage_name` | Label/name for the retrieved passage (only with retrieved_passage) | "S3 Durability Documentation" |
| `model_identifier` | Model ID tied to this output (only included when output_text present; row value overrides --model-id) | "anthropic.claude-3-sonnet-20240229-v1:0" |
| `knowledge_base_identifier` | KB/RAG source ID (only included when output_text present; row value overrides --kb-id) | "aws-docs-kb-001" |
| `metadata_*` | Any metadata for the retrieved passage; only applied if retrieved_passage present | `metadata_source`, `metadata_documentId` |