"""Fusion Agent - Decision Fusion Agent (Rule + LLM hybrid fusion strategy)"""
from typing import Dict, Any, Tuple
from loguru import logger
import math

from ..llm.deepseek_client import DeepSeekClient


class FusionAgent:
    """Fusion Decision Agent - Comprehensive investment decision integrating technical, sentiment, and fundamental analysis"""

    # signal mapping to numeric values
    SIGNAL_SCORES = {
        'STRONG_BUY': 2.0,
        'BUY': 1.0,
        'HOLD': 0.0,
        'SELL': -1.0,
        'STRONG_SELL': -2.0,
        'BULLISH': 1.0,
        'BEARISH': -1.0,
        'NEUTRAL': 0.0,
        'POSITIVE': 1.0,
        'NEGATIVE': -1.0
    }

    def __init__(self, llm_client: DeepSeekClient = None, use_llm: bool = False):
        """
        Initialize fusion decision agent

        Args:
            llm_client: LLM client
            use_llm: whether to use LLM for fusion assistance (default False, rule-based only)
        """
        self.llm_client = llm_client or DeepSeekClient(use_hkbu=True)
        self.use_llm = use_llm
        logger.info(f"FusionAgent initialized (LLM: {use_llm})")

    def _detect_signal_conflict(
        self,
        tech_signal: str,
        sent_signal: str,
        lstm_prediction: float = None
    ) -> Tuple[bool, str, float]:
        """
        Multi-dimensional signal conflict detection (enhanced)

        Args:
            tech_signal: technical signal
            sent_signal: sentiment signal
            lstm_prediction: LSTM prediction value (optional)

        Returns:
            (is_conflict, conflict_description, conflict_severity 0-1)
        """
        tech_score = self.SIGNAL_SCORES.get(tech_signal, 0)
        sent_score = self.SIGNAL_SCORES.get(sent_signal, 0)
        lstm_score = max(-1.0, min(1.0, lstm_prediction * 10)) if lstm_prediction is not None else 0

        conflicts = []
        severity = 0.0

        # 1. technical vs sentiment (weight 0.5)
        if tech_score * sent_score < 0:  # opposite directions
            severity += 0.5
            conflicts.append(f"Technical({tech_signal}) vs Sentiment({sent_signal}) conflict")

        # 2. technical vs LSTM (weight 0.4)
        if lstm_prediction is not None and tech_score * lstm_score < 0:
            severity += 0.4
            conflicts.append(f"Technical({tech_signal}) vs LSTM({lstm_prediction:.2%}) conflict")

        # 3. sentiment vs LSTM (weight 0.3)
        if lstm_prediction is not None and sent_score * lstm_score < 0:
            severity += 0.3
            conflicts.append(f"Sentiment({sent_signal}) vs LSTM conflict")

        conflict_level = min(1.0, severity)
        conflict_desc = "; ".join(conflicts) if conflicts else ""

        return conflict_level > 0.3, conflict_desc, conflict_level

    def _assess_risk_factor(self, fundamental: Dict[str, Any]) -> float:
        """
        Assess risk factor based on fundamental data (enhanced: weighted sum)

        Args:
            fundamental: fundamental data

        Returns:
            risk factor (0.7-1.3, lower value = higher risk)
        """
        # check if fundamental data is valid
        has_valid_data = fundamental and any(
            fundamental.get(key) for key in ['PE', 'PB', 'ROE', 'Beta', 'market_cap']
        )

        if not has_valid_data:
            logger.info("Using industry default fundamental data for risk assessment")
            fundamental = self._get_default_fundamental()

        # use weighted sum instead of product to avoid factor amplification
        # each factor contributes a risk offset (-0.3 to +0.3), mapped to [0.7, 1.3]
        risk_offset = 0.0

        # 1. PE ratio assessment (weight 0.3, high PE = high risk)
        pe_ratio = fundamental.get('PE', 20)
        if pe_ratio > 0:
            if pe_ratio > 50:
                risk_offset -= 0.3  # extremely high PE, high risk
            elif pe_ratio > 30:
                risk_offset -= 0.15  # high PE, medium risk
            elif pe_ratio < 15:
                risk_offset += 0.2  # low PE, low valuation opportunity

        # 2. PB ratio assessment (weight 0.2, high PB = high risk)
        pb_ratio = fundamental.get('PB', 3)
        if pb_ratio > 0:
            if pb_ratio > 10:
                risk_offset -= 0.2
            elif pb_ratio > 5:
                risk_offset -= 0.1
            elif pb_ratio < 2:
                risk_offset += 0.1

        # 3. ROE assessment (weight 0.3, low ROE = high risk)
        roe = fundamental.get('ROE', 0.15)
        if roe > 0:
            if roe > 0.2:
                risk_offset += 0.3  # high ROE, quality company
            elif roe > 0.15:
                risk_offset += 0.15
            elif roe < 0.1:
                risk_offset -= 0.2  # low ROE, poor profitability

        # 4. Beta assessment (weight 0.4, most important! high Beta = high risk)
        beta = fundamental.get('Beta', 1.0)
        if beta > 1.5:
            risk_offset -= 0.4  # high volatility, high risk
        elif beta > 1.2:
            risk_offset -= 0.2
        elif beta < 0.8:
            risk_offset += 0.3  # low volatility, defensive
        elif beta < 0.6:
            risk_offset += 0.4  # very low volatility, strongly defensive

        # 5. Market cap assessment (weight 0.2, large cap has lower risk)
        market_cap = fundamental.get('market_cap', 0)
        if market_cap > 0:
            if market_cap > 1e12:  # ultra large cap (>1T)
                risk_offset += 0.2
            elif market_cap > 5e11:  # large cap (>50B)
                risk_offset += 0.1
            elif market_cap < 1e11:  # small cap (<10B)
                risk_offset -= 0.2

        # map to risk factor [0.7, 1.3]
        risk_factor = 1.0 + risk_offset
        risk_factor = max(0.7, min(1.3, risk_factor))

        logger.info(
            f"Risk factor assessment completed: {risk_factor:.2f} "
            f"(PE={pe_ratio:.1f}, PB={pb_ratio:.1f}, ROE={roe:.1%}, Beta={beta:.2f}, MarketCap={market_cap/1e11:.1f}B)"
        )

        return risk_factor

    def _get_default_fundamental(self) -> Dict[str, Any]:
        """
        Get industry default fundamental data

        Returns:
            dict containing industry averages
        """
        return {
            'PE': 20,       # industry average PE
            'PB': 3,        # industry average PB
            'ROE': 0.15,    # industry average ROE
            'Beta': 1.0,    # market average Beta
            'market_cap': 5e11  # mid-cap
        }

    def _calculate_dynamic_weights(
        self,
        tech_confidence: float,
        sent_confidence: float,
        fundamental: Dict[str, Any]
    ) -> Tuple[float, float]:
        """
        Calculate dynamic weights based on confidence and fundamentals

        Args:
            tech_confidence: technical confidence (0-1)
            sent_confidence: sentiment confidence (0-1)
            fundamental: fundamental data

        Returns:
            (technical_weight, sentiment_weight) - sum to 1
        """
        # base weights
        base_tech_weight = 0.6
        base_sent_weight = 0.4

        # ensure fundamental data is valid
        if not fundamental or not any(
            fundamental.get(key) for key in ['PE', 'PB', 'ROE', 'Beta', 'market_cap']
        ):
            fundamental = self._get_default_fundamental()

        # 1. adjust based on confidence
        # higher confidence gets more weight
        total_confidence = tech_confidence + sent_confidence
        if total_confidence > 0:
            tech_weight = base_tech_weight * (0.8 + 0.4 * tech_confidence)
            sent_weight = base_sent_weight * (0.8 + 0.4 * sent_confidence)
        else:
            tech_weight = base_tech_weight
            sent_weight = base_sent_weight

        # 2. adjust based on market cap (large cap trusts technical more, small cap trusts sentiment more)
        market_cap = fundamental.get('market_cap', 5e11)
        if market_cap > 1e12:  # ultra large cap
            tech_weight *= 1.05
            sent_weight *= 0.95
        elif market_cap < 1e11:  # small cap
            tech_weight *= 0.95
            sent_weight *= 1.05

        # 3. adjust based on PE (high valuation trusts sentiment more, low valuation trusts technical more)
        pe_ratio = fundamental.get('PE', 20)
        if pe_ratio > 40:
            sent_weight *= 1.1
            tech_weight *= 0.9
        elif pe_ratio < 20:
            tech_weight *= 1.1
            sent_weight *= 0.9

        # normalize weights to sum to 1
        total_weight = tech_weight + sent_weight
        if total_weight > 0:
            tech_weight = tech_weight / total_weight
            sent_weight = sent_weight / total_weight
        else:
            tech_weight = base_tech_weight
            sent_weight = base_sent_weight

        logger.info(f"Dynamic weights calculated: technical={tech_weight:.2%}, sentiment={sent_weight:.2%}")
        return tech_weight, sent_weight

    def _rule_based_fusion(
        self,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fundamental: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Rule-based fusion (enhanced, incorporating LSTM prediction)

        Args:
            technical: technical analysis result
            sentiment: sentiment analysis result
            fundamental: fundamental data

        Returns:
            investment decision
        """
        # 1. get base signals and confidence
        tech_signal = technical.get('signal', 'HOLD')
        sent_signal = sentiment.get('signal', 'NEUTRAL')
        tech_confidence = technical.get('confidence', 0.5)
        sent_confidence = sentiment.get('confidence', 0.5)

        tech_score = self.SIGNAL_SCORES.get(tech_signal, 0)
        sent_score = self.SIGNAL_SCORES.get(sent_signal, 0)

        # 2. extract LSTM prediction and convert to score
        lstm_prediction = technical.get('lstm_prediction')
        lstm_score = 0.0
        if lstm_prediction is not None:
            # map predicted return to score: ±10% linearly mapped to ±1
            # e.g.: +10% -> 1, -10% -> -1, 0% -> 0
            lstm_score = max(-1.0, min(1.0, lstm_prediction * 10))
            logger.info(f"LSTM prediction: {lstm_prediction:.4f}, converted score: {lstm_score:.2f}")

        # 2. detect signal conflicts (enhanced: consider LSTM)
        has_conflict, conflict_desc, conflict_level = self._detect_signal_conflict(
            tech_signal, sent_signal, lstm_prediction
        )

        # adjust confidence based on conflict severity
        if has_conflict:
            decay_factor = 1.0 - 0.3 * conflict_level  # more severe conflict, more decay (0.7-1.0)
            tech_confidence *= decay_factor
            sent_confidence *= decay_factor
            logger.warning(f"Signal conflict detected (severity={conflict_level:.2f}): {conflict_desc}")

        # 3. calculate risk factor
        risk_factor = self._assess_risk_factor(fundamental)

        # 4. calculate dynamic weights (technical vs sentiment)
        tech_weight, sent_weight = self._calculate_dynamic_weights(
            tech_confidence, sent_confidence, fundamental
        )

        # 4.1 allocate internal technical weights (traditional indicators vs LSTM prediction)
        # strategy: keep total technical weight constant, split between traditional and LSTM
        #  - stronger LSTM prediction → higher LSTM ratio (30%-50%)
        #  - traditional technical always retains at least 50% weight
        if lstm_prediction is not None:
            lstm_strength = min(1.0, abs(lstm_prediction) * 20)  # 10% prediction = strongest
            lstm_ratio = 0.3 + 0.2 * lstm_strength  # LSTM 30%-50%
            traditional_ratio = 1.0 - lstm_ratio  # traditional 50%-70%
            traditional_tech_weight = tech_weight * traditional_ratio
            lstm_weight = tech_weight * lstm_ratio
            logger.info(
                f"LSTM weight allocation: strength={lstm_strength:.2f}, "
                f"traditional={traditional_ratio:.1%}, LSTM={lstm_ratio:.1%}"
            )
        else:
            traditional_tech_weight = tech_weight
            lstm_weight = 0.0

        # 5. weighted sum (including LSTM prediction score)
        weighted_score = (
            tech_score * traditional_tech_weight * tech_confidence +
            sent_score * sent_confidence * sent_weight +
            lstm_score * lstm_weight
        ) * risk_factor

        logger.info(
            f"Fusion calculation: technical={tech_score}*{traditional_tech_weight:.1f}*{tech_confidence:.1f}, "
            f"LSTM={lstm_score:.2f}*{lstm_weight:.1f}, "
            f"sentiment={sent_score}*{sent_confidence:.1f}*{sent_weight:.1f}, "
            f"risk_adjust={risk_factor:.2f}, final_score={weighted_score:.2f}"
        )

        # 6. decision thresholds (add more intermediate levels)
        if weighted_score >= 1.2:
            action = 'STRONG_BUY'
            position = '80'
        elif weighted_score >= 0.5:
            action = 'BUY'
            position = '60'
        elif weighted_score >= 0.2:
            action = 'BUY'
            position = '40'
        elif weighted_score >= -0.2:
            action = 'HOLD'
            position = '30'
        elif weighted_score >= -0.5:
            action = 'SELL'
            position = '15'
        elif weighted_score >= -1.2:
            action = 'SELL'
            position = '5'
        else:
            action = 'STRONG_SELL'
            position = '0'

        # 7. generate reasoning
        reasoning_parts = [
            f"Technical {tech_signal}({tech_confidence:.0%})",
            f"Sentiment {sent_signal}({sent_confidence:.0%})",
            f"Fundamental risk assessment {risk_factor:.2f}"
        ]
        if lstm_prediction is not None:
            lstm_signal = "BULLISH" if lstm_prediction > 0.02 else ("BEARISH" if lstm_prediction < -0.02 else "NEUTRAL")
            reasoning_parts.append(f"LSTM {lstm_signal}({lstm_prediction*100:.1f}%)")

        reasoning = ". ".join(reasoning_parts) + ". "

        if has_conflict:
            reasoning += f"{conflict_desc}. "
        reasoning += f"Fusion score {weighted_score:.2f}, recommend {action}"

        # 8. risk warning
        risk_warning = ""
        if has_conflict:
            risk_warning += "⚠️ Technical and sentiment signals inconsistent, recommend controlling order size. "
        if risk_factor < 0.85:
            risk_warning += "⚠️ Fundamental risk indicators elevated, recommend caution. "
        if tech_confidence < 0.4 or sent_confidence < 0.4:
            risk_warning += "⚠️ Low confidence in some analysis dimensions, decision reference value decreased. "
        if not risk_warning:
            risk_warning = "📊 Investment involves risks, recommend adjusting position based on risk tolerance."

        return {
            'action': action,
            'position': position,
            'reasoning': reasoning,
            'risk_warning': risk_warning,
            'fusion_score': weighted_score,  # return fusion score for tracing
            'conflict_detected': has_conflict
        }

    def fuse(
        self,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fundamental: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Fuse multi-dimensional signals to make investment decision

        Args:
            technical: technical analysis result
            sentiment: sentiment analysis result
            fundamental: fundamental data

        Returns:
            investment decision
        """
        try:
            # prioritize rule-based fusion
            result = self._rule_based_fusion(technical, sentiment, fundamental)

            # optional: LLM-assisted verification
            if self.use_llm:
                try:
                    logger.info("Using LLM to verify fusion decision...")
                    llm_result = self.llm_client.fuse_signals(technical, sentiment, fundamental)
                    llm_action = llm_result.get('action', result['action'])

                    # if LLM and rule decisions agree, increase confidence
                    if llm_action == result['action']:
                        result['reasoning'] += " (LLM verified)"
                    else:
                        logger.warning(f"Rule and LLM decisions inconsistent: {result['action']} vs {llm_action}")
                        result['reasoning'] += f" (LLM suggests: {llm_action})"

                except Exception as e:
                    logger.warning(f"LLM verification failed, using rule fusion: {e}")
                    result['reasoning'] += " (LLM call failed)"

            logger.info(f"Fusion decision: {result['action']}, position: {result['position']}%")
            return result

        except Exception as e:
            logger.error(f"Rule-based fusion failed: {e}")
            # extreme fallback
            return {
                'action': 'HOLD',
                'position': '30',
                'reasoning': f'Fusion processing exception: {e}',
                'risk_warning': 'System exception, recommend pausing trading',
                'fusion_score': 0.0,
                'conflict_detected': False
            }

    def analyze(
        self,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fundamental: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Perform fusion analysis

        Args:
            technical: technical analysis result
            sentiment: sentiment analysis result
            fundamental: fundamental data

        Returns:
            fusion decision result
        """
        logger.info("Starting fusion analysis...")

        decision = self.fuse(technical, sentiment, fundamental)

        return {
            'fusion_result': decision,
            'inputs': {
                'technical': technical.get('signal'),
                'sentiment': sentiment.get('signal'),
                'fundamental': fundamental
            }
        }
