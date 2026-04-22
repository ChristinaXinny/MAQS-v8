"""Report Agent - Report Generation Agent (supports both template and LLM modes)"""
from typing import Dict, Any
from loguru import logger
from datetime import datetime

from .report_template import ReportTemplate
from ..llm.deepseek_client import DeepSeekClient


class ReportAgent:
    """Report Generation Agent - supports both template and LLM modes"""

    def __init__(self, use_template: bool = True, llm_client: DeepSeekClient = None):
        """
        Initialize report generation agent

        Args:
            use_template: whether to use template engine (True=template, False=LLM)
            llm_client: LLM client
        """
        self.use_template = use_template
        self.template = ReportTemplate()
        self.llm_client = llm_client or DeepSeekClient(use_hkbu=True)

        mode = "Template Mode" if use_template else "HKBU LLM Mode"
        logger.info(f"ReportAgent initialized ({mode})")

    def generate(
        self,
        ticker: str,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fusion: Dict[str, Any],
        fundamental: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Generate structured investment report

        Args:
            ticker: stock ticker
            technical: technical analysis
            sentiment: sentiment analysis
            fusion: fusion decision
            fundamental: fundamental data

        Returns:
            investment report
        """
        logger.info(f"Generating investment report: {ticker} (mode: {'template' if self.use_template else 'HKBU LLM'})")

        if self.use_template:
            # use template engine to generate quick report
            return self._generate_template_report(ticker, technical, sentiment, fusion, fundamental)
        else:
            # use LLM to generate detailed report
            return self._generate_llm_report(ticker, technical, sentiment, fusion, fundamental)

    def _generate_template_report(
        self,
        ticker: str,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fusion: Dict[str, Any],
        fundamental: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Generate report using template engine"""
        return self.template.generate_report(
            ticker=ticker,
            technical=technical,
            sentiment=sentiment,
            fusion=fusion,
            fundamental=fundamental
        )

    def _generate_llm_report(
        self,
        ticker: str,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fusion: Dict[str, Any],
        fundamental: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Generate detailed report using LLM"""
        try:
            # prepare analysis data
            analysis_data = self._prepare_analysis_data(ticker, technical, sentiment, fusion, fundamental)

            # construct prompt
            prompt = self._construct_llm_prompt(ticker, analysis_data)

            # call LLM to generate report
            logger.info("Calling HKBU LLM to generate detailed analysis report...")
            response = self.llm_client.generate_report(
                prompt=prompt,
                system_prompt="You are a professional stock analyst skilled at generating investment recommendation reports based on technical, sentiment, and fundamental data.",
                json_output=False  # Return natural language text
            )

            # parse LLM response
            report = self._parse_llm_response(response, ticker, fusion)

            logger.info(f"HKBU LLM report generation completed: {report.get('action', 'HOLD')}")
            return report

        except Exception as e:
            logger.error(f"HKBU LLM report generation failed: {e}, falling back to template mode")
            # fallback to template mode
            return self._generate_template_report(ticker, technical, sentiment, fusion, fundamental)

    def _prepare_analysis_data(
        self,
        ticker: str,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fusion: Dict[str, Any],
        fundamental: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """Prepare analysis data for LLM"""
        return {
            'ticker': ticker,
            'technical_signal': technical.get('signal', 'HOLD'),
            'technical_confidence': technical.get('confidence', 0.5),
            'technical_reasons': technical.get('reasons', []),
            'sentiment_signal': sentiment.get('signal', 'NEUTRAL'),
            'sentiment_score': sentiment.get('sentiment_score', 0),
            'sentiment_confidence': sentiment.get('confidence', 0.5),
            'sentiment_positive_count': sentiment.get('details', {}).get('positive_count', 0),
            'sentiment_negative_count': sentiment.get('details', {}).get('negative_count', 0),
            'fusion_action': fusion.get('action', 'HOLD'),
            'fusion_position': fusion.get('position', '30'),
            'fusion_reasoning': fusion.get('reasoning', ''),
            'fundamental': fundamental
        }

    def _construct_llm_prompt(self, ticker: str, analysis_data: Dict[str, Any]) -> str:
        """Construct LLM prompt"""
        current_date = datetime.now().strftime("%Y-%m-%d")

        prompt = f"""
Please generate a detailed investment analysis report for {ticker} stock based on the following multi-dimensional analysis data:

Investment Analysis Report: {ticker}
Date: {current_date}
Analyst: HKBU-GenAI
Target Audience: Medium- to long-term investors, swing traders

## Analysis Data

### Technical Analysis
- Signal: {analysis_data['technical_signal']}
- Confidence: {analysis_data['technical_confidence']:.1%}
- Reasons: {', '.join(analysis_data['technical_reasons'])}

### Sentiment Analysis
- Signal: {analysis_data['sentiment_signal']}
- Sentiment Score: {analysis_data['sentiment_score']:.3f}
- Confidence: {analysis_data['sentiment_confidence']:.1%}
- Positive News: {analysis_data['sentiment_positive_count']} items
- Negative News: {analysis_data['sentiment_negative_count']} items

### Fusion Decision
- Action: {analysis_data['fusion_action']}
- Position: {analysis_data['fusion_position']}%
- Reasoning: {analysis_data['fusion_reasoning']}

### Fundamental Data
"""

        # add fundamental information
        if analysis_data.get('fundamental'):
            fund = analysis_data['fundamental']
            if fund.get('PE'):
                prompt += f"- P/E Ratio: {fund['PE']:.1f}\n"
            if fund.get('ROE'):
                prompt += f"- ROE: {fund['ROE']:.1%}\n"
            if fund.get('Beta'):
                prompt += f"- Beta: {fund['Beta']:.2f}\n"
            if fund.get('market_cap'):
                prompt += f"- Market Cap: {fund['market_cap']/1e9:.0f}B\n"
        else:
            prompt += "- Fundamental Data: Not available\n"

        prompt += """
## Report Requirements

Please generate a detailed analysis report with the following format and content:

**Report Header:**
- Investment Analysis Report: [Stock Name] ([Ticker])
- Date: [Current Date]
- Analyst: HKBU-GenAI
- Target Audience: Medium- to long-term investors, swing traders

**Main Content:**
1. **Investment Recommendation**: Clear Buy/Hold/Sell recommendation with specific position percentage
2. **Detailed Reasoning**: Comprehensive analysis reasoning based on technical, sentiment, and fundamental aspects
3. **Risk Warning**: Identify major risk factors and considerations
4. **Trading Strategy**: Specific entry timing and stop-loss level suggestions

Please output in professional stock analysis report format with:
- Clear logic and thorough reasoning
- Professional yet accessible language
- Prominent risk warnings
- Actionable trading suggestions
- Complete report header with date and analyst information
"""

        return prompt

    def _parse_llm_response(self, response: Dict[str, str], ticker: str, fusion: Dict[str, Any]) -> Dict[str, Any]:
        """Parse LLM response"""
        try:
            # extract actual text content from response dict
            if isinstance(response, dict):
                # prefer raw_response, then response
                response_text = response.get('raw_response', response.get('response', str(response)))
            else:
                response_text = str(response)

            # use fusion data as base, add LLM-generated text
            report = {
                'ticker': ticker,
                'action': fusion.get('action', 'HOLD'),
                'position': fusion.get('position', '30'),
                'reasoning': response_text,  # LLM-generated complete text
                'risk_warning': "Investment involves risks, please make decisions carefully.",
                'source': 'Generated by HKBU LLM',
                'technical_summary': "Technical Analysis: See LLM generated report",
                'sentiment_summary': "Sentiment Analysis: See LLM generated report",
                'fundamental_summary': "Fundamental Analysis: See LLM generated report"
            }

            return report

        except Exception as e:
            logger.error(f"LLM response parsing failed: {e}")
            # return basic report
            return {
                'ticker': ticker,
                'action': fusion.get('action', 'HOLD'),
                'position': fusion.get('position', '30'),
                'reasoning': str(response),
                'risk_warning': "Investment involves risks, please make decisions carefully.",
                'source': 'HKBU LLM (partial parsing failed)'
            }

    def analyze(
        self,
        ticker: str,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fusion: Dict[str, Any],
        fundamental: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        Perform report generation

        Args:
            ticker: stock ticker
            technical: technical analysis
            sentiment: sentiment analysis
            fusion: fusion decision
            fundamental: fundamental data

        Returns:
            investment report
        """
        return self.generate(ticker, technical, sentiment, fusion, fundamental)
