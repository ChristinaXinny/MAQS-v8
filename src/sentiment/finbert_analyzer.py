"""FinBERT Sentiment Analysis Module"""
from typing import List, Dict
from loguru import logger
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import numpy as np
import os
import warnings
import logging

# 清理环境输出
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
os.environ['TRANSFORMERS_NO_PROGRESS_BARS'] = '1'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

# 设置transformers日志级别
logging.getLogger('transformers').setLevel(logging.ERROR)
logging.getLogger('huggingface_hub').setLevel(logging.ERROR)


class FinBertAnalyzer:
    """FinBERT Sentiment Analyzer - 使用真正的FinBERT模型进行金融文本情感分析"""

    def __init__(self, model_path: str = "yiyanghkust/finbert-tone"):
        """
        Initialize FinBERT analyzer

        Args:
            model_path: Hugging Face模型名称或本地模型路径
        """
        self.model_path = model_path
        self.available = False
        self.model = None
        self.tokenizer = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 标签映射：FinBERT输出索引对应的情感
        # 索引 0: neutral, 索引 1: positive, 索引 2: negative
        self.finbert_label_map = {0: 'neutral', 1: 'positive', 2: 'negative'}

        # 加载模型
        self._load_model()

    def _load_model(self):
        """Load FinBERT model"""
        try:
            # 完全抑制transformers的详细输出
            from transformers import logging as transformers_logging
            transformers_logging.set_verbosity(logging.CRITICAL)

            # 抑制进度条和警告
            os.environ['TRANSFORMERS_NO_PROGRESS_BARS'] = '1'
            os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'

            # 加载FinBERT模型和分词器（完全静默模式）
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.tokenizer = BertTokenizer.from_pretrained(
                    self.model_path,
                    local_files_only=False
                )
                self.model = BertForSequenceClassification.from_pretrained(
                    self.model_path,
                    use_safetensors=True,
                    local_files_only=False
                )
            self.model.to(self.device)
            self.model.eval()
            self.available = True

            logger.info("FinBERT model loaded successfully!")

        except Exception as e:
            logger.error(f"Failed to load FinBERT model: {e}")
            self.available = False

    def _convert_label_to_score(self, label: str, probabilities: Dict[str, float]) -> float:
        """
        Convert sentiment label and probabilities to sentiment score (-1 to 1)

        Args:
            label: sentiment label ('positive', 'neutral', 'negative')
            probabilities: dict of probabilities for each label

        Returns:
            sentiment score in range [-1, 1]
        """
        # 使用加权概率计算情感分数
        # positive: +1, neutral: 0, negative: -1
        positive_prob = probabilities.get('positive', 0)
        neutral_prob = probabilities.get('neutral', 0)
        negative_prob = probabilities.get('negative', 0)

        sentiment_score = (positive_prob * 1.0) + (neutral_prob * 0.0) + (negative_prob * -1.0)
        return sentiment_score

    def _calculate_confidence(self, probabilities: Dict[str, float], label: str) -> float:
        """
        Calculate confidence score based on prediction probabilities

        Args:
            probabilities: dict of probabilities for each label
            label: predicted label

        Returns:
            confidence score (0-1)
        """
        # 使用预测标签的概率作为置信度
        return probabilities.get(label, 0.5)

    def _fallback_analysis(self, text: str) -> Dict[str, float]:
        """
        Keyword-based fallback sentiment analysis (当FinBERT模型不可用时使用)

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
        Analyze single text sentiment using FinBERT

        Args:
            text: input text

        Returns:
            sentiment score dict
        """
        # 如果FinBERT模型可用，使用它进行分析
        if self.available and self.model is not None and self.tokenizer is not None:
            try:
                # 使用FinBERT进行情感分析
                with torch.no_grad():
                    # 编码文本
                    inputs = self.tokenizer(
                        text,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512
                    )

                    # 将输入移到正确的设备
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # 获取模型预测
                    outputs = self.model(**inputs)
                    predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

                    # 获取预测结果
                    predicted_index = torch.argmax(predictions, dim=-1).item()
                    predicted_label = self.finbert_label_map[predicted_index]

                    # 获取概率
                    probs = predictions[0].cpu().numpy()
                    probabilities = {
                        'neutral': float(probs[0]),
                        'positive': float(probs[1]),
                        'negative': float(probs[2])
                    }

                    # 计算情感分数
                    sentiment_score = self._convert_label_to_score(predicted_label, probabilities)

                    # 计算置信度
                    confidence = self._calculate_confidence(probabilities, predicted_label)

                    return {
                        'label': predicted_label,
                        'confidence': confidence,
                        'sentiment_score': sentiment_score,
                        'probabilities': probabilities
                    }

            except Exception as e:
                logger.warning(f"FinBERT analysis failed: {e}, using fallback")
                # 如果FinBERT失败，使用fallback

        # Fallback: 关键词情感分析
        return self._fallback_analysis(text)

    def analyze_batch(self, texts: List[str], batch_size: int = 8) -> List[Dict[str, float]]:
        """
        Batch analyze text sentiment using FinBERT with batching

        Args:
            texts: list of texts
            batch_size: batch size for processing

        Returns:
            list of sentiment scores
        """
        results = []

        # 如果FinBERT模型可用，使用批量处理
        if self.available and self.model is not None and self.tokenizer is not None:
            try:
                # 分批处理
                for i in range(0, len(texts), batch_size):
                    batch_texts = texts[i:i + batch_size]

                    # 编码文本
                    inputs = self.tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512
                    )

                    # 将输入移到正确的设备
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}

                    # 获取模型预测
                    with torch.no_grad():
                        outputs = self.model(**inputs)
                        predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)

                        # 处理每个预测结果
                        probs = predictions.cpu().numpy()
                        for j, prob in enumerate(probs):
                            predicted_index = np.argmax(prob)
                            predicted_label = self.finbert_label_map[predicted_index]

                            probabilities = {
                                'neutral': float(prob[0]),
                                'positive': float(prob[1]),
                                'negative': float(prob[2])
                            }

                            sentiment_score = self._convert_label_to_score(predicted_label, probabilities)
                            confidence = self._calculate_confidence(probabilities, predicted_label)

                            results.append({
                                'label': predicted_label,
                                'confidence': confidence,
                                'sentiment_score': sentiment_score,
                                'probabilities': probabilities
                            })

                logger.info(f"Batch sentiment analysis completed, total {len(texts)} items")
                return results

            except Exception as e:
                logger.warning(f"Batch FinBERT analysis failed: {e}, falling back to single processing")
                # 如果批量处理失败，使用单个处理
                results = []

        # Fallback: 单个处理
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
        Analyze news data sentiment using FinBERT

        Args:
            news_df: news DataFrame
            text_col: text column name

        Returns:
            DataFrame with sentiment columns added
        """
        if news_df.empty:
            logger.warning("Empty news dataframe provided")
            return news_df

        # 批量分析新闻情感
        texts = news_df[text_col].tolist()
        results = self.analyze_batch(texts)

        # 添加结果到DataFrame
        news_df['sentiment_score'] = [r['sentiment_score'] for r in results]
        news_df['sentiment_label'] = [r['label'] for r in results]
        news_df['sentiment_confidence'] = [r['confidence'] for r in results]

        # 添加概率列
        news_df['positive_prob'] = [r['probabilities']['positive'] for r in results]
        news_df['neutral_prob'] = [r['probabilities']['neutral'] for r in results]
        news_df['negative_prob'] = [r['probabilities']['negative'] for r in results]

        avg_score = np.mean([r['sentiment_score'] for r in results])
        logger.info(f"News sentiment analysis completed, average score: {avg_score:.4f}")

        return news_df


# Export
__all__ = ['FinBertAnalyzer']
