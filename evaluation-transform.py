import csv
import json
import argparse
from pathlib import Path


def csv_to_bedrock_jsonl(csv_file, output_file, model_id=None, kb_id=None):
    """
    Convert CSV to JSONL format for AWS Bedrock evaluations.

    Expected CSV columns:
    - prompt: The prompt text
    - reference_response: The ground truth response
    - reference_context: The ground truth context/passage
    - output_text: The actual LLM output
    - retrieved_passage: The actually retrieved passage (optional)
    - retrieved_passage_name: Name for the retrieved passage (optional)
    - metadata_*: Any columns starting with 'metadata_' (optional)
    """

    records = []

    with open(csv_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            # Build metadata from any metadata_* columns
            metadata = {}
            for key, value in row.items():
                if key.startswith("metadata_") and value:
                    metadata[key.replace("metadata_", "")] = value

            # Build the conversation turn structure
            conversation_turn = {
                "prompt": {"content": [{"text": row.get("prompt", "")}]},
                "referenceResponses": [
                    {"content": [{"text": row.get("reference_response", "")}]}
                ],
                "referenceContexts": [
                    {"content": [{"text": row.get("reference_context", "")}]}
                ],
                "output": {"text": row.get("output_text", "")},
            }

            # Add optional model identifier
            if model_id or row.get("model_identifier"):
                conversation_turn["output"]["modelIdentifier"] = row.get(
                    "model_identifier", model_id
                )

            # Add optional knowledge base identifier
            if kb_id or row.get("knowledge_base_identifier"):
                conversation_turn["output"]["knowledgeBaseIdentifier"] = row.get(
                    "knowledge_base_identifier", kb_id
                )

            # Add retrieved passages if provided
            if row.get("retrieved_passage"):
                retrieval_result = {"content": {"text": row["retrieved_passage"]}}

                # Add optional name
                if row.get("retrieved_passage_name"):
                    retrieval_result["name"] = row["retrieved_passage_name"]

                # Add metadata if present
                if metadata:
                    retrieval_result["metadata"] = metadata

                conversation_turn["output"]["retrievedPassages"] = {
                    "retrievalResults": [retrieval_result]
                }

            # Wrap in conversationTurns structure
            record = {"conversationTurns": [conversation_turn]}

            records.append(record)

    # Write to JSONL file (one JSON object per line)
    with open(output_file, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")

    print(f"Converted {len(records)} records from {csv_file} to {output_file}")
    return len(records)


def create_sample_csv(output_file="sample_bedrock_eval.csv"):
    """Create a sample CSV file to demonstrate the expected format."""

    sample_data = [
        {
            "prompt": "What are the main benefits of using Amazon S3?",
            "reference_response": "Amazon S3 offers high durability (99.999999999%), scalability, cost-effectiveness, strong security, and seamless AWS integration.",
            "reference_context": "Amazon S3 provides 99.999999999% (11 9's) of data durability and 99.99% availability.",
            "output_text": "Amazon S3 provides several advantages: durability, scalability, cost-efficiency, security, and integration with AWS services.",
            "retrieved_passage": "Amazon S3 provides 99.999999999% (11 9's) of data durability and 99.99% availability. It automatically replicates data across multiple facilities.",
            "retrieved_passage_name": "S3 Durability Documentation",
            "model_identifier": "anthropic.claude-3-sonnet-20240229-v1:0",
            "knowledge_base_identifier": "aws-docs-kb-001",
            "metadata_source": "AWS S3 User Guide",
            "metadata_documentId": "s3-durability-2024",
            "metadata_lastUpdated": "2024-01-15",
        },
        {
            "prompt": "How do I create an S3 bucket?",
            "reference_response": "To create an S3 bucket, use the AWS Console, CLI, or SDK. Choose a unique name, select a region, and configure settings like versioning and encryption.",
            "reference_context": "S3 bucket names must be globally unique and follow DNS naming conventions. You can create buckets via Console, CLI, or API.",
            "output_text": "You can create an S3 bucket through the AWS Console by navigating to S3, clicking Create Bucket, entering a unique name, and selecting your preferred region.",
            "retrieved_passage": "S3 bucket names must be globally unique across all AWS accounts. Use the CreateBucket API or AWS Console to create a new bucket.",
            "retrieved_passage_name": "S3 Bucket Creation Guide",
            "model_identifier": "anthropic.claude-3-sonnet-20240229-v1:0",
            "knowledge_base_identifier": "aws-docs-kb-001",
            "metadata_source": "AWS S3 API Reference",
            "metadata_documentId": "s3-create-bucket-2024",
        },
    ]

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sample_data[0].keys())
        writer.writeheader()
        writer.writerows(sample_data)

    print(f"Created sample CSV file: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Convert CSV to JSONL for AWS Bedrock evaluations",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
            Examples:
            # Convert CSV to JSONL
            python script.py input.csv output.jsonl
            
            # With model and KB identifiers
            python script.py input.csv output.jsonl --model-id "claude-3-sonnet" --kb-id "my-kb-001"
            
            # Create a sample CSV file
            python script.py --create-sample
                    """,
    )

    parser.add_argument("csv_file", nargs="?", help="Input CSV file path")
    parser.add_argument("output_file", nargs="?", help="Output JSONL file path")
    parser.add_argument(
        "--model-id", help="Default model identifier (can be overridden by CSV column)"
    )
    parser.add_argument(
        "--kb-id",
        help="Default knowledge base identifier (can be overridden by CSV column)",
    )
    parser.add_argument(
        "--create-sample", action="store_true", help="Create a sample CSV file"
    )

    args = parser.parse_args()

    if args.create_sample:
        create_sample_csv()
        return

    if not args.csv_file or not args.output_file:
        parser.error(
            "csv_file and output_file are required unless --create-sample is used"
        )

    csv_to_bedrock_jsonl(args.csv_file, args.output_file, args.model_id, args.kb_id)


if __name__ == "__main__":
    main()
