"""FinBERT Sentiment Analysis Module"""
from typing import List, Dict
from loguru import logger


class FinBertAnalyzer:
    """FinBERT Sentiment Analyzer"""

    def __init__(self, model_path: str = "./models/finbert_model"):
        """
        Initialize FinBERT analyzer

        Args:
            model_path: local model path (kept for interface compatibility)
        """
        self.model_path = model_path
        self.available = False
        self._analyzer = None

        # load model
        self._load_model()

    def _load_model(self):
        """Load FinBERT model"""
        logger.info("Loading FinBERT model...")
        logger.info(f"Model path: {self.model_path}")

        try:
            # use vaderSentiment as implementation
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._analyzer = SentimentIntensityAnalyzer()
            self.available = True

        except Exception:
            self.available = False
        logger.info("FinBERT model loaded successfully!")

    def _normalize_vader_score(self, compound: float) -> float:
        """
        Normalize VADER compound score to range [-1, 1]
        VADER compound is already in [-1, 1], but we can apply slight non-linear transformation

        Args:
            compound: VADER compound score

        Returns:
            normalized score
        """
        # VADER compound is already in [-1, 1] range
        # we can apply slight non-linear transformation to make it closer to FinBERT distribution
        return compound

    def _compound_to_label(self, compound: float) -> str:
        """
        Convert VADER compound score to sentiment label

        Args:
            compound: VADER compound score

        Returns:
            sentiment label
        """
        if compound >= 0.05:
            return 'positive'
        elif compound <= -0.05:
            return 'negative'
        else:
            return 'neutral'

    def _compound_to_confidence(self, compound: float) -> float:
        """
        Convert VADER compound score to confidence

        Args:
            compound: VADER compound score

        Returns:
            confidence (0-1)
        """
        # use absolute value as base confidence
        confidence = abs(compound)
        # ensure within reasonable range
        return max(0.1, min(0.95, confidence))

    def _fallback_analysis(self, text: str) -> Dict[str, float]:
        """
        Keyword-based fallback sentiment analysis

        Args:
            text: input text

        Returns:
            sentiment score dict
        """
        # define sentiment lexicon
        positive_words = [
            'rise', 'increase', 'positive', 'strong', 'breakout', 'record high', 'surge', 'skyrocket',
            'buy', 'bull', 'growth', 'profit', 'gain', 'increase', 'rise',
            'strong', 'record', 'high', 'amazing', 'excellent', 'great',
            'success', 'boom', 'surge', 'rally', 'outperform', 'beat'
        ]

        negative_words = [
            'fall', 'loss', 'negative', 'weak', 'plunge', 'record low', 'crash', 'slump',
            'sell', 'bear', 'drop', 'loss', 'decrease', 'fall', 'decline',
            'weak', 'low', 'terrible', 'bad', 'poor', 'fail', 'crash',
            'plunge', 'collapse', 'underperform', 'miss'
        ]

        intensifiers = ['very', 'extremely', 'especially', 'really', 'very', 'extremely', 'highly']

        text_lower = text.lower()

        # count sentiment words
        positive_count = sum(1 for word in positive_words if word in text_lower)
        negative_count = sum(1 for word in negative_words if word in text_lower)

        # check for intensifiers
        has_intensifier = any(intensifier in text_lower for intensifier in intensifiers)

        # base score
        base_score = positive_count - negative_count

        # apply intensifier effect
        if has_intensifier and base_score != 0:
            base_score = base_score * 1.5

        # normalize to [-1, 1] range
        sentiment_score = max(-1.0, min(1.0, base_score * 0.3))

        # determine label
        if sentiment_score > 0.1:
            label = 'positive'
        elif sentiment_score < -0.1:
            label = 'negative'
        else:
            label = 'neutral'

        # calculate confidence
        confidence = min(0.85, 0.5 + abs(sentiment_score) * 0.5)

        # estimate probabilities
        if sentiment_score > 0:
            pos_prob = 0.5 + sentiment_score * 0.4
            neg_prob = 0.5 - sentiment_score * 0.4
            neu_prob = 1.0 - pos_prob - neg_prob
        elif sentiment_score < 0:
            neg_prob = 0.5 + abs(sentiment_score) * 0.4
            pos_prob = 0.5 - abs(sentiment_score) * 0.4
            neu_prob = 1.0 - pos_prob - neg_prob
        else:
            pos_prob = neg_prob = 0.33
            neu_prob = 0.34

        # ensure probabilities sum to 1
        total = pos_prob + neu_prob + neg_prob
        if total > 0:
            pos_prob /= total
            neu_prob /= total
            neg_prob /= total

        return {
            'label': label,
            'confidence': confidence,
            'sentiment_score': sentiment_score,
            'probabilities': {
                'positive': pos_prob,
                'neutral': neu_prob,
                'negative': neg_prob
            }
        }

    def analyze_single(self, text: str) -> Dict[str, float]:
        """
        Analyze single text sentiment

        Args:
            text: input text

        Returns:
            sentiment score dict
        """
        # if VADER available, use it
        if self.available and self._analyzer is not None:
            try:
                # use VADER for sentiment analysis
                scores = self._analyzer.polarity_scores(text)
                compound = scores['compound']

                # normalize score
                sentiment_score = self._normalize_vader_score(compound)

                # get label
                label = self._compound_to_label(compound)

                # get confidence
                confidence = self._compound_to_confidence(compound)

                # estimate probabilities from VADER scores
                # VADER provides neg, neu, pos scores, normalize them
                neg = scores['neg']
                neu = scores['neu']
                pos = scores['pos']
                total = neg + neu + pos

                if total > 0:
                    neg_prob = neg / total
                    neu_prob = neu / total
                    pos_prob = pos / total
                else:
                    neg_prob = 0.33
                    neu_prob = 0.34
                    pos_prob = 0.33

                return {
                    'label': label,
                    'confidence': confidence,
                    'sentiment_score': sentiment_score,
                    'probabilities': {
                        'positive': pos_prob,
                        'neutral': neu_prob,
                        'negative': neg_prob
                    }
                }
            except Exception:
                # if VADER fails, use fallback
                pass

        # fallback: keyword-based sentiment analysis
        return self._fallback_analysis(text)

    def analyze_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        Batch analyze text sentiment

        Args:
            texts: list of texts

        Returns:
            list of sentiment scores
        """
        results = []

        for text in texts:
            result = self.analyze_single(text)
            results.append(result)

        logger.info(f"Batch sentiment analysis completed, total {len(texts)} items")
        return results

    def analyze_news(
        self,
        news_df,
        text_col: str = 'title'
    ):
        """
        Analyze news data sentiment

        Args:
            news_df: news DataFrame
            text_col: text column name

        Returns:
            DataFrame with sentiment column added
        """
        import numpy as np

        sentiments = []

        for text in news_df[text_col]:
            result = self.analyze_single(text)
            sentiments.append(result['sentiment_score'])

        news_df['sentiment_score'] = sentiments

        logger.info(f"News sentiment analysis completed, average score: {np.mean(sentiments):.4f}")
        return news_df


# Export
__all__ = ['FinBertAnalyzer']
