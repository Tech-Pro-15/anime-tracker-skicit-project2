"""Run the ETL pipeline and optional EDA / ML training."""
import sys

from build_site import build_site
from config import get_last_seasons, settings
from eda import run_eda
from extract import Extractor
from load import Loader
from transform import Transformer


def main() -> None:
    seasons = get_last_seasons(settings.number_of_seasons)
    print("Seasons:", seasons)

    print("\n[1/3] Extract")
    extractor = Extractor(settings.mal_client_id)
    records = extractor.run(seasons)
    print(" ", extractor.stats)
    if extractor.stats.valid == 0:
        print("No valid records, stopping.")
        return

    print("\n[2/3] Transform")
    transformer = Transformer()
    df = transformer.run(records)
    print("  DataFrame shape:", df.shape)

    print("\n[3/3] Load")
    loader = Loader(settings.db_path)
    loaded = loader.run(df)
    print(f"  {loaded} rows saved in {settings.db_path}")
    print(" ", extractor, transformer, loader, sep="\n  ")

    print("\n[Website]")
    build_site(settings.db_path)

    if "--eda" in sys.argv:
        run_eda(settings.db_path)

    if "--train-ml" in sys.argv:
        from train import train_model
        from evaluate import evaluate_model

        train_model(settings.db_path)
        evaluate_model()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, ValueError) as error:
        print("Pipeline failed:", error)
        sys.exit(1)
