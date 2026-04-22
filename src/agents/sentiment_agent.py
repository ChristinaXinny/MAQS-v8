"""Sentiment Agent - Sentiment Analysis Agent (FinBERT)"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List
from loguru import logger
from collections import Counter
import re

from ..sentiment.finbert_analyzer import FinBertAnalyzer


class SentimentAgent:
    """Sentiment Analysis Agent - Uses FinBERT to analyze news sentiment"""

    def __init__(self, model_path: str = "yiyanghkust/finbert-tone"):
        """
        Initialize sentiment analysis agent

        Args:
            model_path: FinBERT model path (Hugging Face model name or local path)
                       Default: "yiyanghkust/finbert-tone" (Hugging Face model)
        """
        self.model_path = model_path
        self.analyzer = FinBertAnalyzer(model_path)
        logger.info(f"SentimentAgent initialized with model: {model_path}")

    def analyze_news(self, news_df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Batch analyze news sentiment

        Args:
            news_df: news DataFrame, must contain 'title' or 'content' column

        Returns:
            list of sentiment analysis results (including original text)
        """
        if news_df.empty:
            logger.warning("News data is empty")
            return []

        # determine text column - support multiple column names
        text_col = None
        date_col = None
        for col in ['title', 'Title', 'headline', 'Headline', 'content', 'Content', 'description', 'Description']:
            if col in news_df.columns:
                text_col = col
                break

        # find date column
        for col in ['Date', 'date', 'published_date', 'Publish_Date']:
            if col in news_df.columns:
                date_col = col
                break

        if text_col is None:
            logger.error("News data missing title/content column")
            return []

        # batch analysis, preserve original info
        results = []
        for idx, row in news_df.iterrows():
            text = row.get(text_col, '')
            if not text or not isinstance(text, str):
                continue

            # sentiment analysis
            sentiment_result = self.analyzer.analyze_single(text)

            # add original info
            result_with_meta = {
                **sentiment_result,
                'text': text[:200] + '...' if len(text) > 200 else text,  # truncate long text
                'date': row.get(date_col) if date_col else None,
                'index': idx
            }
            results.append(result_with_meta)

        logger.info(f"Completed sentiment analysis of {len(results)} news items")
        return results

    def _extract_keywords(self, texts: List[str], top_n: int = 5) -> List[str]:
        """
        Extract keywords from texts

        Args:
            texts: list of texts
            top_n: return top N keywords

        Returns:
            list of keywords
        """
        # simple keyword extraction - based on word frequency
        words = []
        for text in texts:
            # extract English words
            english_words = re.findall(r'\b[A-Z][a-z]+\b', text)
            words.extend([w for w in english_words if len(w) > 2])

            # extract Chinese words (simple segmentation)
            chinese_words = re.findall(r'[\u4e00-\u9fa5]{2,}', text)
            words.extend(chinese_words)

        # filter common words
        stop_words = {'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her', 'was', 'one', 'our', 'out', 'with', 'said', 'this', 'that', 'will', 'from', 'they', 'have', 'been', 'which', 'their', 'would', 'about', 'could', 'after', 'stock', 'shares', 'company', 'percent'}

        filtered_words = [w for w in words if w.lower() not in stop_words and len(w) > 2]

        # count word frequency
        word_counts = Counter(filtered_words)

        return [word for word, count in word_counts.most_common(top_n)]

    def _analyze_trend(self, sentiment_results: List[Dict[str, Any]]) -> str:
        """
        Analyze sentiment trend

        Args:
            sentiment_results: sentiment analysis result list

        Returns:
            trend description: 'improving', 'stable', 'deteriorating'
        """
        if len(sentiment_results) < 3:
            return 'stable'

        # sort by index (assuming index is time order)
        sorted_results = sorted(sentiment_results, key=lambda x: x.get('index', 0))

        # calculate average score for first half and second half
        mid_point = len(sorted_results) // 2
        first_half_avg = np.mean([r['sentiment_score'] for r in sorted_results[:mid_point]])
        second_half_avg = np.mean([r['sentiment_score'] for r in sorted_results[mid_point:]])

        # determine trend
        if second_half_avg - first_half_avg > 0.1:
            return 'improving'
        elif first_half_avg - second_half_avg > 0.1:
            return 'deteriorating'
        else:
            return 'stable'

    def aggregate_sentiment(
        self,
        sentiment_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """
        Aggregate sentiment scores into sentiment index (enhanced)

        Args:
            sentiment_results: list of sentiment analysis results

        Returns:
            aggregated sentiment data (including detailed info)
        """
        if not sentiment_results:
            return {
                'sentiment_score': 0.0,
                'signal': 'NEUTRAL',
                'trend': 'stable',
                'confidence': 0.0,
                'positive_count': 0,
                'negative_count': 0,
                'neutral_count': 0,
                'total_count': 0,
                'news_items': []
            }

        # statistics
        positive_results = [r for r in sentiment_results if r['label'] == 'positive']
        negative_results = [r for r in sentiment_results if r['label'] == 'negative']
        neutral_results = [r for r in sentiment_results if r['label'] == 'neutral']

        positive_count = len(positive_results)
        negative_count = len(negative_results)
        neutral_count = len(neutral_results)
        total_count = len(sentiment_results)

        # calculate average sentiment score (-1 to 1)
        sentiment_score = np.mean([r['sentiment_score'] for r in sentiment_results])

        # determine signal based on score (更敏感的阈值)
        if sentiment_score > 0.15:  # 从0.3降低到0.15
            signal = 'BUY'
        elif sentiment_score < -0.15:  # 从-0.3调整到-0.15
            signal = 'SELL'
        else:
            signal = 'NEUTRAL'

        # calculate confidence (based on sentiment strength)
        avg_confidence = np.mean([r['confidence'] for r in sentiment_results])

        # extract keywords
        positive_keywords = self._extract_keywords([r.get('text', '') for r in positive_results], top_n=5) if positive_results else []
        negative_keywords = self._extract_keywords([r.get('text', '') for r in negative_results], top_n=5) if negative_results else []

        # analyze trend
        trend = self._analyze_trend(sentiment_results)

        # find extreme sentiment news
        most_positive = max(positive_results, key=lambda x: x['sentiment_score']) if positive_results else None
        most_negative = min(negative_results, key=lambda x: x['sentiment_score']) if negative_results else None

        # sort news by absolute sentiment score (top 20)
        sorted_news = sorted(sentiment_results, key=lambda x: abs(x['sentiment_score']), reverse=True)[:20]

        return {
            'sentiment_score': round(sentiment_score, 4),
            'signal': signal,
            'confidence': round(avg_confidence, 2),
            'positive_count': positive_count,
            'negative_count': negative_count,
            'neutral_count': neutral_count,
            'total_count': total_count,
            'positive_ratio': round(positive_count / total_count, 2) if total_count > 0 else 0,
            'trend': trend,
            'positive_keywords': positive_keywords,
            'negative_keywords': negative_keywords,
            'most_positive': most_positive,
            'most_negative': most_negative,
            'news_items': sorted_news
        }

    def analyze(self, news_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform sentiment analysis (enhanced)

        Args:
            news_df: news data

        Returns:
            sentiment analysis result (including detailed info)
        """
        logger.info("Starting sentiment analysis...")

        # 1. batch sentiment analysis
        sentiment_results = self.analyze_news(news_df)

        # 2. aggregate sentiment
        aggregated = self.aggregate_sentiment(sentiment_results)

        # 3. generate reasons
        reasons = []
        trend_text = {
            'improving': 'Sentiment trend improving',
            'stable': 'Sentiment trend stable',
            'deteriorating': 'Sentiment trend deteriorating'
        }

        if aggregated['sentiment_score'] > 0.3:
            reasons.append(f"Bullish sentiment, average score {aggregated['sentiment_score']:.2f}")
            reasons.append(f"Positive news accounts for {aggregated['positive_ratio']*100:.0f}%")
        elif aggregated['sentiment_score'] < -0.3:
            reasons.append(f"Bearish sentiment, average score {aggregated['sentiment_score']:.2f}")
            reasons.append(f"{aggregated['negative_count']} negative news items")
        else:
            reasons.append("Neutral sentiment, balanced bullish and bearish")

        reasons.append(trend_text.get(aggregated['trend'], 'Sentiment trend stable'))

        return {
            'signal': aggregated['signal'],
            'confidence': aggregated['confidence'],
            'sentiment_score': aggregated['sentiment_score'],
            'reasons': reasons,
            'details': {
                'positive_count': aggregated['positive_count'],
                'negative_count': aggregated['negative_count'],
                'neutral_count': aggregated['neutral_count'],
                'total_count': aggregated['total_count'],
                # newly added detailed info
                'trend': aggregated['trend'],
                'positive_keywords': aggregated.get('positive_keywords', []),
                'negative_keywords': aggregated.get('negative_keywords', []),
                'most_positive': {
                    'text': aggregated.get('most_positive', {}).get('text', ''),
                    'score': aggregated.get('most_positive', {}).get('sentiment_score', 0)
                } if aggregated.get('most_positive') else None,
                'most_negative': {
                    'text': aggregated.get('most_negative', {}).get('text', ''),
                    'score': aggregated.get('most_negative', {}).get('sentiment_score', 0)
                } if aggregated.get('most_negative') else None,
                'news_items': aggregated.get('news_items', [])
            }
        }
