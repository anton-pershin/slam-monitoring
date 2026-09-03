import csv
import json
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from slam_monitoring.utils.common import get_config_path

CONFIG_NAME = "config_main"


def dump_evaluation_reports(records, eval_cases_dict, output_dir="."):
    """
    Dump evaluation data to summary JSON and raw CSV files.

    Args:
        records: List of result_dict from storage adapter
        eval_cases_dict: Dict mapping collection names to lists of eval cases
        output_dir: Directory to save the files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)

    # Prepare summary data for JSON
    summary_data = []

    # Prepare raw data for CSV
    csv_rows = []

    for record in records:
        # Get the appropriate eval cases for this record
        collection_name = record["eval_case_collection"]
        eval_cases = eval_cases_dict[collection_name]

        # Summary data (non-list information + average score)
        summary_record = {
            "group_id": record["group_id"],
            "timestamp": record["timestamp"],
            "model": record["model"],
            "eval_case_collection": record["eval_case_collection"],
            "average_score": (
                sum(record["scores"]) / len(record["scores"]) if record["scores"] else 0
            ),
        }
        summary_data.append(summary_record)

        # Raw data (list information with shared indices)
        scores = record["scores"]
        model_answers = record["model_answers"]

        for i, (score, model_answer) in enumerate(zip(scores, model_answers)):
            # Get corresponding input and groundtruth from eval_cases
            if i < len(eval_cases):
                eval_case = eval_cases[i]
                model_input = eval_case["x"]
                groundtruth = eval_case["y_true"]
            else:
                model_input = None
                groundtruth = None

            csv_row = {
                "group_id": record["group_id"],
                "timestamp": record["timestamp"],
                "model": record["model"],
                "eval_case_collection": record["eval_case_collection"],
                "index": i,
                "score": score,
                "model_answer": model_answer,
                "model_input": str(model_input) if model_input is not None else "None",
                "groundtruth": str(groundtruth) if groundtruth is not None else "None",
            }
            csv_rows.append(csv_row)

    # Write summary JSON
    summary_file = output_dir / "summary_eval_report.json"
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)

    # Write raw CSV
    csv_file = output_dir / "raw_eval_report.csv"
    if csv_rows:
        fieldnames = [
            "group_id",
            "timestamp",
            "model",
            "eval_case_collection",
            "index",
            "score",
            "model_answer",
            "model_input",
            "groundtruth",
        ]

        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)
    else:
        # Create empty CSV file with headers
        fieldnames = [
            "group_id",
            "timestamp",
            "model",
            "eval_case_collection",
            "index",
            "score",
            "model_answer",
            "model_input",
            "groundtruth",
        ]

        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

    print(f"Reports saved to {summary_file} and {csv_file}")


def main(cfg: DictConfig) -> None:
    eval_storage_adapter = instantiate(cfg.storage_adapter)
    records = eval_storage_adapter.load(cfg.search_regex)

    # Collect unique eval_case_collections from records
    unique_collections = set()
    for record in records:
        unique_collections.add(record["eval_case_collection"])

    # Load all eval_case_collections and convert to lists
    eval_cases_dict = {}
    for collection_name in unique_collections:
        # Transform collection name: "abc__def" -> "abc/def.yaml"
        collection_path = collection_name.replace("__", "/") + ".yaml"
        full_path = Path(cfg.slam_shared_config) / "collection" / collection_path

        # Load and instantiate the collection
        collection_cfg = OmegaConf.load(full_path)
        collection_cfg = OmegaConf.create(
            {
                "collection": collection_cfg,
                "dataset_root": cfg.dataset_root,
            }
        )
        OmegaConf.resolve(collection_cfg)
        eval_case_collection = instantiate(collection_cfg.collection)
        eval_case_collection.load()

        # Convert iterator to list once
        eval_cases_dict[collection_name] = list(eval_case_collection)

    # Dump evaluation reports with eval cases lists
    dump_evaluation_reports(records, eval_cases_dict)


if __name__ == "__main__":
    hydra.main(
        config_path=str(get_config_path()),
        config_name=CONFIG_NAME,
        version_base="1.3",
    )(main)()
