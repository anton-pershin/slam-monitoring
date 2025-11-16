from omegaconf import DictConfig, OmegaConf
import hydra
from hydra.utils import instantiate

from slam_monitoring.utils.common import get_config_path

CONFIG_NAME = "config_main"


def main(cfg: DictConfig) -> None:
     
    collection_cfg = OmegaConf.load(cfg.eval_case_collection_yaml)
    eval_case_collection = instantiate(collection_cfg)
    eval_storage_adapter = instantiate(cfg.storage_adapter)
    records = eval_storage_adapter.load(cfg.search_regex)

    # records will have a list of result_dict like this:
#    result_dict = {
#        "group_id": group_id,
#        "timestamp": datetime_now.timestamp(),
#        "model": model.name,
#        "eval_case_collection": eval_case_collection.name,
#        "scores": scores,
#        "model_answers": model_answers
#    }
    # where scores is a list of integers and model_answers is a list of strings
    # scores and model_answers share indices


if __name__ == "__main__":
    hydra.main(
        config_path=str(get_config_path()),
        config_name=CONFIG_NAME,
        version_base="1.3",
    )(main)()
