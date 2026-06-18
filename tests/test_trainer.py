from app.training.dataset import build_synthetic_dataset, time_split
from app.training.trainer import train_baseline


def test_train_baseline_produces_artifact(tmp_path):
    df = build_synthetic_dataset(symbols=["AAPL", "MSFT"])
    train_df, test_df = time_split(df, test_ratio=0.3)
    result = train_baseline(
        train_df,
        test_df,
        artifact_dir=tmp_path,
        model_version="unit-test",
    )
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metadata.json").exists()
    assert result.metrics.accuracy > 0
