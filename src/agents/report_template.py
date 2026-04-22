"""Report Template Engine - Generate investment reports using structured templates instead of LLM"""
from typing import Dict, Any
from loguru import logger
from datetime import datetime


class ReportTemplate:
    """Investment Report Template Engine"""

    # Action recommendation templates
    ACTION_TEMPLATES = {
        'STRONG_BUY': {
            'emoji': '🟢🟢',
            'strength': 'Strongly Bullish',
            'description': 'Multiple dimensions show strong buy signals, recommend active position building'
        },
        'BUY': {
            'emoji': '🟢',
            'strength': 'Bullish',
            'description': 'Both technical and sentiment analysis are positive, recommend building position'
        },
        'HOLD': {
            'emoji': '🟡',
            'strength': 'Neutral',
            'description': 'Mixed technical and sentiment signals, recommend watch or small position'
        },
        'SELL': {
            'emoji': '🔴',
            'strength': 'Bearish',
            'description': 'Sell signals detected, recommend reducing position or wait and see'
        },
        'STRONG_SELL': {
            'emoji': '🔴🔴',
            'strength': 'Strongly Bearish',
            'description': 'Multiple dimensions show strong sell signals, recommend clearing position or avoid'
        }
    }

    @staticmethod
    def _format_signal_text(signal_type: str, signal: str, confidence: float, reasons: list) -> str:
        """Format signal text"""
        emoji_map = {
            'BUY': '📈', 'SELL': '📉', 'HOLD': '➡️',
            'POSITIVE': '😊', 'NEGATIVE': '😞', 'NEUTRAL': '😐',
            'BULLISH': '🐂', 'BEARISH': '🐻'
        }
        emoji = emoji_map.get(signal, '•')

        text = f"{emoji} {signal_type} Analysis: {signal} (Confidence {confidence:.0%})\n"
        for i, reason in enumerate(reasons[:3], 1):  # Show max 3 reasons
            text += f"   {i}. {reason}\n"

        return text

    @staticmethod
    def _format_fundamental_text(fundamental: Dict[str, Any]) -> str:
        """Format fundamental text"""
        if not fundamental:
            return "   📊 Fundamental Data: No available data\n"

        text = "   📊 Fundamental Indicators:\n"

        if 'PE' in fundamental:
            pe = fundamental['PE']
            if pe > 0:
                pe_text = "Slightly High" if pe > 40 else "Reasonable" if pe > 15 else "Low"
                text += f"      • PE Ratio: {pe:.1f}x ({pe_text})\n"

        if 'ROE' in fundamental:
            roe = fundamental['ROE']
            roe_text = "Excellent" if roe > 0.2 else "Good" if roe > 0.1 else "Needs Improvement"
            text += f"      • ROE: {roe:.1%} ({roe_text})\n"

        if 'market_cap' in fundamental:
            cap = fundamental['market_cap']
            if cap > 1e12:
                cap_text = "Mega Cap"
            elif cap > 1e11:
                cap_text = "Large Cap"
            elif cap > 1e10:
                cap_text = "Mid Cap"
            else:
                cap_text = "Small Cap"
            text += f"      • Market Cap: ${cap/1e9:.0f}B ({cap_text})\n"

        if 'Beta' in fundamental:
            beta = fundamental['Beta']
            beta_text = "High Volatility" if beta > 1.5 else "Low Volatility" if beta < 0.8 else "Medium Volatility"
            text += f"      • Beta: {beta:.2f} ({beta_text})\n"

        return text

    @classmethod
    def generate_report(
        cls,
        ticker: str,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fusion: Dict[str, Any],
        fundamental: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Generate structured investment report

        Args:
            ticker: Stock ticker
            technical: Technical analysis results
            sentiment: Sentiment analysis results
            fusion: Fusion decision results
            fundamental: Fundamental data

        Returns:
            Structured report dictionary
        """
        action = fusion.get('action', 'HOLD')
        position = fusion.get('position', '30')
        fusion_score = fusion.get('fusion_score', 0)
        conflict_detected = fusion.get('conflict_detected', False)

        action_template = cls.ACTION_TEMPLATES.get(action, cls.ACTION_TEMPLATES['HOLD'])

        # Build complete report
        report = {
            'ticker': ticker,
            'action': action,
            'position': position,
            'strength': action_template['strength'],
            'emoji': action_template['emoji'],
        }

        # Technical summary
        tech_signal = technical.get('signal', 'HOLD')
        tech_confidence = technical.get('confidence', 0.5)
        tech_reasons = technical.get('reasons', [])
        report['technical_summary'] = cls._format_signal_text('Technical', tech_signal, tech_confidence, tech_reasons)

        # Sentiment summary
        sent_signal = sentiment.get('signal', 'NEUTRAL')
        sent_confidence = sentiment.get('confidence', 0.5)
        sent_reasons = sentiment.get('reasons', [])
        report['sentiment_summary'] = cls._format_signal_text('Sentiment', sent_signal, sent_confidence, sent_reasons)

        # Fundamental summary
        report['fundamental_summary'] = cls._format_fundamental_text(fundamental)

        # Comprehensive analysis reasoning
        current_date = datetime.now().strftime("%Y-%m-%d")

        reasoning = f"""
{action_template['emoji']} 【Investment Recommendation】{action_template['strength'].upper()}

**Report Details:**
- Stock: {ticker}
- Date: {current_date}
- Analyst: HKBU-GenAI
- Target Audience: Medium- to long-term investors, swing traders

{action_template['description']}

【Analysis Reasoning】
{fusion.get('reasoning', 'Comprehensive multi-dimensional analysis')}

【Expected Trend】
Based on fusion score {fusion_score:.2f}, stock price is expected to have {"uptrend" if fusion_score > 0 else "downtrend" if fusion_score < 0 else "sideways"} possibility.
"""

        if conflict_detected:
            reasoning += "\n⚠️ 【Risk Warning】Technical and sentiment analysis show divergence, recommend risk control."

        report['reasoning'] = reasoning.strip()

        # Risk assessment
        report['risk_warning'] = fusion.get('risk_warning', 'Investment involves risks')

        logger.info(f"Report generation completed: {ticker} - {action} (Position: {position}%)")

        return report

    @classmethod
    def format_for_display(cls, report: Dict[str, Any]) -> str:
        """
        Format report for frontend display

        Args:
            report: Report dictionary

        Returns:
            Formatted display text
        """
        current_date = datetime.now().strftime("%Y-%m-%d")

        text = f"""
╔════════════════════════════════════════════════════════════════╗
║         Investment Analysis Report: {report['ticker']}
║         Date: {current_date}
║         Analyst: HKBU-GenAI
║         Target Audience: Medium- to long-term investors
╠════════════════════════════════════════════════════════════════╣
║
║  {report['emoji']} Recommended Action: {report['action']}
║  Suggested Position: {report['position']}%
║  Strength: {report['strength']}
║
╠════════════════════════════════════════════════════════════════╣
║ 【Technical Analysis】
║
{report['technical_summary']}║
╠════════════════════════════════════════════════════════════════╣
║ 【Sentiment Analysis】
║
{report['sentiment_summary']}║
╠════════════════════════════════════════════════════════════════╣
║ 【Fundamental Analysis】
║
{report['fundamental_summary']}║
╠════════════════════════════════════════════════════════════════╣
║ 【Comprehensive Analysis】
║
{chr(10).join(["║ " + line for line in report['reasoning'].split(chr(10))])}
║
╠════════════════════════════════════════════════════════════════╣
║ 【Risk Warning】
║
{chr(10).join(["║ " + line for line in report['risk_warning'].split(chr(10))])}
║
╚════════════════════════════════════════════════════════════════╝
"""
        return text
