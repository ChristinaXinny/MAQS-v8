"""System Test Script - Verify all components work correctly"""
import sys
from pathlib import Path

# add project path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger


def test_data_agent():
    """Test Data Agent"""
    logger.info("=== Testing Data Agent ===")

    from src.agents.data_agent import DataAgent

    agent = DataAgent()

    # test loading price data
    price_data = agent.get_price_data("AAPL", dataset="realtime")
    logger.info(f"Price data: {len(price_data)} rows")

    # test loading fundamental
    fundamental = agent.get_fundamental("AAPL")
    logger.info(f"Fundamental data: {fundamental}")

    # test loading news
    news = agent.get_news("AAPL", limit=10)
    logger.info(f"News data: {len(news)} items")

    return True


def test_technical_agent():
    """Test Technical Agent"""
    logger.info("=== Testing Technical Agent ===")

    from src.agents.data_agent import DataAgent
    from src.agents.technical_agent import TechnicalAgent

    data_agent = DataAgent()
    technical_agent = TechnicalAgent()

    price_data = data_agent.get_price_data("AAPL", dataset="realtime")

    if not price_data.empty:
        result = technical_agent.analyze(price_data)
        logger.info(f"Technical analysis result: {result['signal']}, confidence: {result['confidence']}")
        return True
    else:
        logger.warning("No price data, skipping test")
        return False


def test_sentiment_agent():
    """Test Sentiment Agent"""
    logger.info("=== Testing Sentiment Agent ===")

    from src.agents.data_agent import DataAgent
    from src.agents.sentiment_agent import SentimentAgent

    data_agent = DataAgent()
    sentiment_agent = SentimentAgent()

    news_data = data_agent.get_news("AAPL", limit=20)

    if not news_data.empty:
        result = sentiment_agent.analyze(news_data)
        logger.info(f"Sentiment analysis result: {result['signal']}, score: {result['sentiment_score']}")
        return True
    else:
        logger.warning("No news data, skipping test")
        return False


def test_llm_client():
    """Test LLM client"""
    logger.info("=== Testing LLM Client ===")

    from src.llm.deepseek_client import DeepSeekClient

    client = DeepSeekClient(use_hkbu=True)

    # simple test
    messages = [
        {"role": "system", "content": "You are a test assistant."},
        {"role": "user", "content": "Please reply 'Test successful'"}
    ]

    try:
        response = client.chat(messages, max_tokens=50)
        logger.info(f"LLM response: {response}")
        return True
    except Exception as e:
        logger.error(f"LLM test failed: {e}")
        return False


def test_workflow():
    """Test complete workflow"""
    logger.info("=== Testing Complete Workflow ===")

    from src.agents.langgraph_workflow import StockAnalysisWorkflow

    try:
        workflow = StockAnalysisWorkflow()
        result = workflow.run("AAPL")

        logger.info(f"Workflow test completed")
        logger.info(f"Final recommendation: {result.get('report', {}).get('action', 'N/A')}")

        return True
    except Exception as e:
        logger.error(f"Workflow test failed: {e}")
        return False


def main():
    """Main test function"""
    logger.info("Starting system test...")

    results = {}

    # test components
    results['data_agent'] = test_data_agent()
    results['llm_client'] = test_llm_client()
    results['technical_agent'] = test_technical_agent()
    results['sentiment_agent'] = test_sentiment_agent()
    results['workflow'] = test_workflow()

    # summary
    logger.info("\n=== Test Results Summary ===")
    for name, passed in results.items():
        status = "✅ Passed" if passed else "❌ Failed"
        logger.info(f"{name}: {status}")

    all_passed = all(results.values())

    if all_passed:
        logger.success("\n🎉 All tests passed! System is ready to use.")
    else:
        logger.warning("\n⚠️ Some tests failed, please check configuration and data.")


if __name__ == "__main__":
    main()
