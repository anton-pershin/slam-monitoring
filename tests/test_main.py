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
        
        # Mock eval_cases_dict (now contains lists directly)
        eval_cases_dict = {
            "test_collection": [
                {"x": "input1", "y_true": "ground1"},
                {"x": "input2", "y_true": "ground2"},
                {"x": "input3", "y_true": "ground3"}
            ]
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_evaluation_reports(records, eval_cases_dict, temp_dir)
            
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

    def test_dump_evaluation_reports_multiple_collections(self):
        """Test handling of multiple eval case collections"""
        records = [
            {
                "group_id": "test_group_1",
                "timestamp": 1234567890.0,
                "model": "test_model",
                "eval_case_collection": "collection_a",
                "scores": [85, 90],
                "model_answers": ["answer1", "answer2"]
            },
            {
                "group_id": "test_group_2", 
                "timestamp": 1234567891.0,
                "model": "test_model_2",
                "eval_case_collection": "collection_b",
                "scores": [80],
                "model_answers": ["answer3"]
            }
        ]
        
        eval_cases_dict = {
            "collection_a": [
                {"x": "input1", "y_true": "ground1"},
                {"x": "input2", "y_true": "ground2"}
            ],
            "collection_b": [
                {"x": "input3", "y_true": "ground3"}
            ]
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_evaluation_reports(records, eval_cases_dict, temp_dir)
            
            csv_file = Path(temp_dir) / "raw_eval_report.csv"
            with open(csv_file, 'r') as f:
                reader = csv.DictReader(f)
                rows = list(reader)
            
            assert len(rows) == 3
            assert rows[0]["eval_case_collection"] == "collection_a"
            assert rows[0]["model_input"] == "input1"
            assert rows[2]["eval_case_collection"] == "collection_b"
            assert rows[2]["model_input"] == "input3"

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
        
        eval_cases_dict = {
            "test_collection": []
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_evaluation_reports(records, eval_cases_dict, temp_dir)
            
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
        eval_cases_dict = {
            "test_collection": [
                {"x": "input1", "y_true": "ground1"},
                {"x": "input2", "y_true": "ground2"}
            ]
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            dump_evaluation_reports(records, eval_cases_dict, temp_dir)
            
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
        
        eval_cases_dict = {
            "test_collection": [{"x": "input1", "y_true": "ground1"}]
        }
        
        with tempfile.TemporaryDirectory() as temp_dir:
            new_dir = Path(temp_dir) / "new_subdir"
            assert not new_dir.exists()
            
            dump_evaluation_reports(records, eval_cases_dict, new_dir)
            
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
        mock_cfg.eval_case_collection_root = "/path/to/collections"
        mock_cfg.storage_adapter = {"_target_": "test.adapter"}
        mock_cfg.search_regex = "test_regex"
        mock_cfg.dataset_root = "/path/to/datasets"
        
        # Mock collection config (dict is used to avoid OmegaConf rejecting Mock objects)
        mock_collection_cfg = {"_target_": "test.collection"}
        mock_omegaconf_load.return_value = mock_collection_cfg
        
        # Mock instantiated objects
        mock_eval_case_collection = Mock()
        # Mock the iterator behavior - return a list when converted to list
        mock_eval_cases = [{"x": "input1", "y_true": "ground1"}]
        mock_eval_case_collection.__iter__ = Mock(return_value=iter(mock_eval_cases))
        mock_eval_case_collection.load.return_value = None
        
        mock_storage_adapter = Mock()
        mock_records = [
            {"eval_case_collection": "test__collection"},
            {"eval_case_collection": "test__collection"}
        ]
        mock_storage_adapter.load.return_value = mock_records
        
        # Mock instantiate to return different objects based on call order
        def mock_instantiate_side_effect(config):
            if config == mock_cfg.storage_adapter:
                return mock_storage_adapter
            else:
                return mock_eval_case_collection
        
        mock_instantiate.side_effect = mock_instantiate_side_effect
        
        # Call main
        main(mock_cfg)
        
        # Verify calls
        mock_omegaconf_load.assert_called_once_with(Path("/path/to/collections/test/collection.yaml"))
        assert mock_instantiate.call_count == 2  # storage adapter + eval case collection
        mock_storage_adapter.load.assert_called_once_with("test_regex")
        mock_eval_case_collection.load.assert_called_once()
        
        # Verify dump_evaluation_reports was called with records and eval_cases_dict
        mock_dump_reports.assert_called_once()
        call_args = mock_dump_reports.call_args[0]
        assert call_args[0] == mock_records  # records
        assert isinstance(call_args[1], dict)  # eval_cases_dict
        assert "test__collection" in call_args[1]  # collection name as key
        assert call_args[1]["test__collection"] == mock_eval_cases  # should be the list

    @patch('slam_monitoring.scripts.main.dump_evaluation_reports')
    @patch('slam_monitoring.scripts.main.instantiate')
    @patch('slam_monitoring.scripts.main.OmegaConf.load')
    def test_main_multiple_collections(self, mock_omegaconf_load, mock_instantiate, mock_dump_reports):
        """Test main function with multiple different collections"""
        # Mock configuration
        mock_cfg = Mock()
        mock_cfg.eval_case_collection_root = "/path/to/collections"
        mock_cfg.storage_adapter = {"_target_": "test.adapter"}
        mock_cfg.search_regex = "test_regex"
        mock_cfg.dataset_root = "/path/to/datasets"

        # Mock collection config (dict return value to avoid OmegaConf rejecting Mock objects)
        mock_omegaconf_load.return_value = {"_target_": "test.collection"}
        
        # Mock storage adapter
        mock_storage_adapter = Mock()
        mock_records = [
            {"eval_case_collection": "collection__a"},
            {"eval_case_collection": "collection__b"},
            {"eval_case_collection": "collection__a"}  # duplicate
        ]
        mock_storage_adapter.load.return_value = mock_records
        
        # Mock eval case collections with different data
        mock_eval_cases_a = [{"x": "input_a", "y_true": "ground_a"}]
        mock_eval_cases_b = [{"x": "input_b", "y_true": "ground_b"}]
        
        def mock_instantiate_side_effect(config):
            if config == mock_cfg.storage_adapter:
                return mock_storage_adapter
            else:
                # Return different collections based on call order
                mock_collection = Mock()
                mock_collection.load.return_value = None
                # Alternate between the two collections
                if mock_instantiate.call_count == 2:  # First collection call
                    mock_collection.__iter__ = Mock(return_value=iter(mock_eval_cases_a))
                else:  # Second collection call
                    mock_collection.__iter__ = Mock(return_value=iter(mock_eval_cases_b))
                return mock_collection
        
        mock_instantiate.side_effect = mock_instantiate_side_effect
        
        # Call main
        main(mock_cfg)
        
        # Verify OmegaConf.load was called for each unique collection
        assert mock_omegaconf_load.call_count == 2
        expected_calls = [
            Path("/path/to/collections/collection/a.yaml"),
            Path("/path/to/collections/collection/b.yaml")
        ]
        actual_calls = [call[0][0] for call in mock_omegaconf_load.call_args_list]
        assert set(actual_calls) == set(expected_calls)
        
        # Verify dump_evaluation_reports was called with both collections
        mock_dump_reports.assert_called_once()
        call_args = mock_dump_reports.call_args[0]
        eval_cases_dict = call_args[1]
        assert len(eval_cases_dict) == 2
        assert "collection__a" in eval_cases_dict
        assert "collection__b" in eval_cases_dict
