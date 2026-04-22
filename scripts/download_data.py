"""Data Download Script"""
import sys
from pathlib import Path

# add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data.data_fetcher import DataFetcher
from src.utils.logger import logger
from src.utils.config_loader import ConfigLoader


def main():
    """Main function"""
    logger.info("Starting data download...")

    # load config
    config = ConfigLoader()
    tickers = config.get_stocks()
    stocks_config = config.get('stocks', {})

    start_date = stocks_config.get('start_date', '2020-01-01')
    end_date = stocks_config.get('end_date', '2025-12-31')

    logger.info(f"Stock list: {tickers}")
    logger.info(f"Date range: {start_date} to {end_date}")

    # create data fetcher
    fetcher = DataFetcher()

    # batch download
    results = fetcher.fetch_multiple_stocks(tickers, start_date, end_date)

    logger.info(f"Data download completed! Successfully downloaded {len(results)} stocks")

    # create sample news data
    from src.data.news_loader import NewsLoader
    news_loader = NewsLoader()
    news_loader.create_sample_news()

    logger.info("Sample news data created")


if __name__ == "__main__":
    main()
