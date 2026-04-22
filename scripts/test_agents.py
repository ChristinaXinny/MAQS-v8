"""Agent Workflow Test Script"""
import sys
from pathlib import Path

# add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.agents.coordinator import CoordinatorAgent
from src.utils.logger import logger
from src.utils.config_loader import ConfigLoader


def main():
    """Main function"""
    logger.info("Starting agent workflow test...")

    # load config
    config = ConfigLoader()

    # create coordinator
    coordinator = CoordinatorAgent(config.config)

    # test ticker
    test_ticker = "AAPL"

    logger.info(f"Test ticker: {test_ticker}")

    try:
        # run complete workflow
        result = coordinator.run(test_ticker)

        # print results
        logger.info("=" * 50)
        logger.info("Test Results:")
        logger.info(f"Ticker: {result['ticker']}")
        logger.info(f"Current Price: ${result['current_price']:.2f}")

        if 'technical_analysis' in result:
            tech = result['technical_analysis']
            logger.info(f"LSTM Prediction: {tech.get('lstm_prediction', 'N/A')}")
            logger.info(f"RSI: {tech.get('rsi', 'N/A')}")

        if 'sentiment_analysis' in result:
            sent = result['sentiment_analysis']
            logger.info(f"Sentiment Score: {sent.get('recent_sentiment', 'N/A')}")

        if 'recommendation' in result:
            rec = result['recommendation']
            logger.info(f"Action: {rec.get('action', 'N/A')}")
            logger.info(f"Confidence: {rec.get('confidence', 'N/A')}")
            logger.info(f"Reason: {rec.get('reason', 'N/A')}")

        logger.info("=" * 50)
        logger.info("Test completed!")

    except Exception as e:
        logger.error(f"Test failed: {e}")
        raise


if __name__ == "__main__":
    main()
