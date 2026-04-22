"""Coordinator Agent - Scheduler Agent (Rule + LLM hybrid decision strategy)"""
from typing import Dict, Any, Literal
from loguru import logger

from ..llm.deepseek_client import DeepSeekClient


class CoordinatorAgent:
    """Scheduler Agent - Makes analysis scheduling decisions based on market environment"""

    def __init__(self, llm_client: DeepSeekClient = None, use_llm: bool = False):
        """
        Initialize scheduler agent

        Args:
            llm_client: LLM client
            use_llm: whether to use LLM for decision assistance (default False, rule-based only)
        """
        self.llm_client = llm_client or DeepSeekClient(use_hkbu=True)
        self.use_llm = use_llm
        logger.info(f"CoordinatorAgent initialized (LLM: {use_llm})")

    def _rule_based_decision(self, market_context: Dict[str, Any]) -> Dict[str, str]:
        """
        Rule-based strategy decision

        Args:
            market_context: market environment information

        Returns:
            strategy decision {priority, reason}
        """
        volatility_level = market_context.get('volatility_level', 'medium')
        data_availability = market_context.get('data_availability', {})
        market_phase = market_context.get('market_phase', 'normal')

        # 1. check data availability
        technical_available = data_availability.get('technical', True)
        sentiment_available = data_availability.get('sentiment', False)
        fundamental_available = data_availability.get('fundamental', False)

        # if some data unavailable, prioritize available analysis
        if not sentiment_available and technical_available:
            return {
                'priority': 'technical_first',
                'reason': 'Sentiment data unavailable, prioritize technical analysis'
            }

        if not technical_available and sentiment_available:
            return {
                'priority': 'sentiment_first',
                'reason': 'Technical data incomplete, prioritize sentiment analysis'
            }

        # 2. decide based on volatility
        if volatility_level == 'high':
            # high volatility environment: sentiment signals more important
            return {
                'priority': 'sentiment_first',
                'reason': f'Market high volatility({volatility_level}), prioritize sentiment signals'
            }

        if volatility_level == 'low':
            # low volatility environment: technical more reliable
            return {
                'priority': 'technical_first',
                'reason': f'Market low volatility({volatility_level}), prioritize technical analysis'
            }

        # 3. normal volatility: balance both
        return {
            'priority': 'parallel',
            'reason': f'Market {volatility_level} volatility, execute technical and sentiment analysis in parallel'
        }

    def decide_strategy(self, market_context: Dict[str, Any]) -> Dict[str, str]:
        """
        Analyze market environment, decide scheduling strategy

        Args:
            market_context: market environment information

        Returns:
            strategy decision dict {priority, reason}
        """
        # prioritize rule-based decision
        decision = self._rule_based_decision(market_context)

        # optional: LLM-assisted verification (when rule decision is uncertain)
        if self.use_llm:
            try:
                logger.info("Using LLM to verify rule decision...")
                llm_result = self.llm_client.coordinate_strategy(market_context)
                llm_priority = llm_result.get('priority', decision['priority'])

                # if LLM and rule decisions agree, increase confidence
                if llm_priority == decision['priority']:
                    decision['reason'] += " (LLM verified)"
                else:
                    logger.warning(f"Rule and LLM decisions inconsistent: {decision['priority']} vs {llm_priority}")
                    # rule takes precedence, only record LLM opinion
                    decision['reason'] += f" (LLM suggests: {llm_priority})"

            except Exception as e:
                logger.warning(f"LLM verification failed, using rule decision: {e}")
                decision['reason'] += " (LLM call failed, using rules only)"

        logger.info(f"Coordination decision: {decision['priority']}, reason: {decision['reason']}")
        return decision

    def analyze(self, market_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform scheduling analysis

        Args:
            market_context: market environment information

        Returns:
            scheduling strategy result
        """
        logger.info("Starting coordination analysis...")

        decision = self.decide_strategy(market_context)

        return {
            'strategy': decision,
            'market_context': market_context
        }
