import json
import os
from typing import Dict

from pyspark.ml import PipelineModel
from pyspark.ml.feature import StandardScalerModel
from pyspark.sql import SparkSession


def save_pipeline(model: PipelineModel, path: str) -> None:
    """
    Save full pipeline (assembler + scaler + kmeans) to GCS/local.
    """
    model.write().overwrite().save(os.path.join(path, "model"))
    # Persist scaler separately for clarity
    scaler = _extract_scaler(model)
    if scaler:
        scaler.write().overwrite().save(os.path.join(path, "scaler"))


def load_pipeline(path: str) -> PipelineModel:
    return PipelineModel.load(os.path.join(path, "model"))


def save_metadata(path: str, metadata: Dict) -> None:
    meta_path = os.path.join(path, "metadata.json")
    if meta_path.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        with fs.open(meta_path, "w") as f:
            json.dump(metadata, f)
    else:
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f)


def load_metadata(path: str) -> Dict:
    meta_path = os.path.join(path, "metadata.json")
    if meta_path.startswith("gs://"):
        import gcsfs
        fs = gcsfs.GCSFileSystem()
        with fs.open(meta_path, "r") as f:
            return json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_scaler(model: PipelineModel):
    """
    Locate StandardScalerModel from pipeline stages.
    """
    for stage in model.stages:
        if isinstance(stage, StandardScalerModel):
            return stage
    return None
