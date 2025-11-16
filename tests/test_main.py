import json
import csv
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch
import pytest

from slam_monitoring.scripts.main import dump_evaluation_reports, main


class TestDumpEvaluationReports:
    
    def test_dump_evaluation_reports_basic(self):
        """Test basic functionality of dump_evaluation_reports"""
        # Mock data
        records = [
            {
                "group_id": "test_group_1",
                "timestamp": 1234567890.0,
                "model": "test_model",
                "eval_case_collection": "test_collection",
                "scores": [85, 90, 75],
                "model_answers": ["answer1", "answer2", "answer3"]
            },
            {
                "group_id": "test_group_2", 
                "timestamp": 1234567891.0,
                "model": "test_model_2",
                "eval_case_collection": "test_collection",
                "scores": [80, 95],
                "model_answers": ["answer4", "answer5"]
            }
        ]
        
        # Mock eval_case_collection
        mock_eval_cases = [
            {"x": "input1", "y_true": "ground1"},
            {"x": "input2", "y_true": "ground2"},
            {"x": "input3", "y_true": "ground3"}
        ]
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_evaluation_reports(records, mock_eval_cases, temp_dir)
            
            # Check JSON file
            json_file = Path(temp_dir) / "summary_eval_report.json"
            assert json_file.exists()
            
            with open(json_file, 'r') as f:
                summary_data = json.load(f)
            
            assert len(summary_data) == 2
            assert summary_data[0]["group_id"] == "test_group_1"
            assert summary_data[0]["average_score"] == 83.33333333333333  # (85+90+75)/3
            assert summary_data[1]["average_score"] == 87.5  # (80+95)/2
            
            # Check CSV file
            csv_file = Path(temp_dir) / "raw_eval_report.csv"
            assert csv_file.exists()
            
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            assert len(rows) == 5  # 3 from first record + 2 from second record
            
            # Check first row
            assert rows[0]["group_id"] == "test_group_1"
            assert rows[0]["score"] == "85"
            assert rows[0]["model_answer"] == "answer1"
            assert rows[0]["model_input"] == "input1"
            assert rows[0]["groundtruth"] == "ground1"
            assert rows[0]["index"] == "0"

    def test_dump_evaluation_reports_empty_scores(self):
        """Test handling of empty scores"""
        records = [
            {
                "group_id": "test_group",
                "timestamp": 1234567890.0,
                "model": "test_model",
                "eval_case_collection": "test_collection",
                "scores": [],
                "model_answers": []
            }
        ]
        
        mock_eval_cases = []
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_evaluation_reports(records, mock_eval_cases, temp_dir)
            
            # Check JSON file
            json_file = Path(temp_dir) / "summary_eval_report.json"
            with open(json_file, 'r') as f:
                summary_data = json.load(f)
            
            assert summary_data[0]["average_score"] == 0

    def test_dump_evaluation_reports_mismatched_lengths(self):
        """Test handling when eval_cases has fewer items than scores"""
        records = [
            {
                "group_id": "test_group",
                "timestamp": 1234567890.0,
                "model": "test_model", 
                "eval_case_collection": "test_collection",
                "scores": [85, 90, 75],
                "model_answers": ["answer1", "answer2", "answer3"]
            }
        ]
        
        # Only 2 eval cases but 3 scores/answers
        mock_eval_cases = [
            {"x": "input1", "y_true": "ground1"},
            {"x": "input2", "y_true": "ground2"}
        ]
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_evaluation_reports(records, mock_eval_cases, temp_dir)
            
            csv_file = Path(temp_dir) / "raw_eval_report.csv"
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            assert len(rows) == 3
            # Third row should have None for input and groundtruth
            assert rows[2]["model_input"] == "None"
            assert rows[2]["groundtruth"] == "None"

    def test_dump_evaluation_reports_creates_directory(self):
        """Test that output directory is created if it doesn't exist"""
        records = [
            {
                "group_id": "test_group",
                "timestamp": 1234567890.0,
                "model": "test_model",
                "eval_case_collection": "test_collection", 
                "scores": [85],
                "model_answers": ["answer1"]
            }
        ]
        
        mock_eval_cases = [{"x": "input1", "y_true": "ground1"}]
        
        with tempfile.TemporaryDirectory() as temp_dir:
            new_dir = Path(temp_dir) / "new_subdir"
            assert not new_dir.exists()
            
            dump_evaluation_reports(records, mock_eval_cases, new_dir)
            
            assert new_dir.exists()
            assert (new_dir / "summary_eval_report.json").exists()
            assert (new_dir / "raw_eval_report.csv").exists()


class TestMain:
    
    @patch('slam_monitoring.scripts.main.dump_evaluation_reports')
    @patch('slam_monitoring.scripts.main.instantiate')
    @patch('slam_monitoring.scripts.main.OmegaConf.load')
    def test_main_calls_dump_evaluation_reports(self, mock_omegaconf_load, mock_instantiate, mock_dump_reports):
        """Test that main function calls dump_evaluation_reports with correct arguments"""
        # Mock configuration
        mock_cfg = Mock()
        mock_cfg.eval_case_collection_yaml = "test_collection.yaml"
        mock_cfg.storage_adapter = {"_target_": "test.adapter"}
        mock_cfg.search_regex = "test_regex"
        
        # Mock collection config
        mock_collection_cfg = Mock()
        mock_omegaconf_load.return_value = mock_collection_cfg
        
        # Mock instantiated objects
        mock_eval_case_collection = Mock()
        mock_eval_cases = [{"test": "eval_case"}]
        mock_eval_case_collection.load.return_value = mock_eval_cases
        
        mock_storage_adapter = Mock()
        mock_records = [{"test": "data"}]
        mock_storage_adapter.load.return_value = mock_records
        
        mock_instantiate.side_effect = [mock_eval_case_collection, mock_storage_adapter]
        
        # Call main
        main(mock_cfg)
        
        # Verify calls
        mock_omegaconf_load.assert_called_once_with("test_collection.yaml")
        assert mock_instantiate.call_count == 2
        mock_storage_adapter.load.assert_called_once_with("test_regex")
        mock_eval_case_collection.load.assert_called_once()
        mock_dump_reports.assert_called_once_with(mock_records, mock_eval_cases)
