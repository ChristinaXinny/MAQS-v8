"""DeepSeek API Client Module - Supports HKBU GenAI Platform"""
import os
import json
import requests
from typing import Dict, Any, List, Optional
from loguru import logger

from ..utils.helpers import get_env


class DeepSeekClient:
    """DeepSeek API Client - Compatible with HKBU GenAI Platform"""

    def __init__(
        self,
        api_key: str = None,
        base_url: str = None,
        use_hkbu: bool = True,
        model: str = "deepseek"
    ):
        """
        Initialize DeepSeek client

        Args:
            api_key: API key
            base_url: API base URL
            use_hkbu: Whether to use HKBU GenAI Platform
            model: Model name
        """
        self.model = model
        self.use_hkbu = use_hkbu

        if use_hkbu:
            self.api_key = api_key or get_env('HKBU_API_KEY')
            self.base_url = base_url or get_env(
                'HKBU_BASE_URL',
                'https://genai.hkbu.edu.hk/api/v0/rest'
            )
            # HKBU specific configuration
            self.hkbu_model_name = "deepseek-v3"
            self.hkbu_api_version = "2024-05-01-preview"
        else:
            self.api_key = api_key or get_env('DEEPSEEK_API_KEY')
            self.base_url = base_url or get_env('DEEPSEEK_BASE_URL', 'https://api.deepseek.com/v1')

        if not self.api_key:
            logger.warning("API key environment variable not set")
            raise ValueError("Please set the corresponding API key environment variable")

        logger.info(f"DeepSeek client initialized successfully (Using {'HKBU' if use_hkbu else 'Official'} API)")

    def _call_hkbu_api(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 2000,
        response_format: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Call HKBU GenAI Platform API

        Args:
            messages: Message list
            temperature: Temperature parameter
            max_tokens: Maximum tokens
            response_format: Response format (e.g., {"type": "json_object"}) - HKBU API may not support

        Returns:
            API response text
        """
        url = f"{self.base_url}/deployments/{self.hkbu_model_name}/chat/completions?api-version={self.hkbu_api_version}"

        headers = {
            "accept": "application/json",
            "Content-Type": "application/json",
            "api-key": self.api_key,
        }

        payload = {
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": 1,
            "stream": False
        }

        # Note: HKBU API may not support response_format parameter, so it's not added
        # If JSON output is needed, explicitly require it in system prompt

        response = requests.post(url, json=payload, headers=headers)

        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            raise Exception(f"API call failed: {response.status_code} - {response.text}")

    def _call_openai_compatible_api(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 2000,
        response_format: Optional[Dict[str, str]] = None
    ) -> str:
        """
        Call OpenAI compatible API (DeepSeek official)

        Args:
            messages: Message list
            temperature: Temperature parameter
            max_tokens: Maximum tokens
            response_format: Response format

        Returns:
            API response text
        """
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url
            )

            kwargs = {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens
            }

            if response_format:
                kwargs["response_format"] = response_format

            response = client.chat.completions.create(**kwargs)
            return response.choices[0].message.content

        except Exception as e:
            raise Exception(f"OpenAI compatible API call failed: {e}")

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: str = None,
        temperature: float = 0.3,
        max_tokens: int = 2000,
        response_format: Optional[Dict[str, str]] = None,
        retry: int = 2
    ) -> str:
        """
        Call DeepSeek chat API

        Args:
            messages: Message list
            model: Model name (default uses the model from initialization)
            temperature: Temperature parameter
            max_tokens: Maximum tokens
            response_format: Response format (e.g., {"type": "json_object"}) - Only valid for OpenAI compatible API
            retry: Number of retries

        Returns:
            API response text
        """
        if model is None:
            model = self.model

        for attempt in range(retry + 1):
            try:
                if self.use_hkbu:
                    # HKBU API: Don't use response_format, require JSON in prompt
                    content = self._call_hkbu_api(
                        messages,
                        temperature,
                        max_tokens,
                        response_format=None  # HKBU doesn't support this parameter
                    )
                else:
                    content = self._call_openai_compatible_api(
                        messages,
                        temperature,
                        max_tokens,
                        response_format
                    )

                logger.info(f"API call successful (Attempt {attempt + 1}/{retry + 1}), returned {len(content)} characters")
                return content

            except Exception as e:
                logger.warning(f"API call failed (Attempt {attempt + 1}/{retry + 1}): {e}")
                if attempt == retry:
                    logger.error(f"API call ultimately failed: {e}")
                    raise

    def generate_report(
        self,
        prompt: str,
        system_prompt: str = None,
        json_output: bool = True
    ) -> Dict[str, Any]:
        """
        Generate investment recommendation report

        Args:
            prompt: Prompt text
            system_prompt: System prompt text
            json_output: Whether to output JSON format

        Returns:
            Report content
        """
        if system_prompt is None:
            system_prompt = "You are a professional stock investment analyst."

        # If JSON output is needed, explicitly require it in system prompt
        if json_output and self.use_hkbu:
            system_prompt += "\n\nPlease return the result in JSON format, without any other text explanation."

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ]

        # HKBU API doesn't support response_format parameter
        response_format = {"type": "json_object"} if (json_output and not self.use_hkbu) else None

        response = self.chat(messages, response_format=response_format)

        if json_output:
            try:
                return json.loads(response)
            except json.JSONDecodeError:
                # Try to extract JSON from response
                try:
                    import re
                    # Find JSON block
                    json_match = re.search(r'\{.*\}', response, re.DOTALL)
                    if json_match:
                        return json.loads(json_match.group())
                except:
                    pass

                logger.warning(f"JSON parsing failed, returning raw text: {response[:100]}...")
                return {"raw_response": response}

        return {"response": response}

    def analyze_technical(
        self,
        indicators: Dict[str, Any],
        prediction: float = None
    ) -> Dict[str, Any]:
        """
        LLM interprets technical indicators

        Args:
            indicators: Technical indicator dictionary
            prediction: LSTM prediction value

        Returns:
            Technical analysis results
        """
        prompt = f"""Please analyze the following technical indicators and provide technical analysis:

Technical indicator data:
{json.dumps(indicators, indent=2, ensure_ascii=False)}

{'LSTM predicts 5-day price change: ' + str(round(prediction * 100, 2)) + '%' if prediction else ''}

Please return analysis results in JSON format, including:
{{
  "signal": "BUY/SELL/HOLD",
  "confidence": confidence between 0.0-1.0,
  "reasons": ["reason 1", "reason 2", "..."]
}}
"""
        return self.generate_report(
            prompt,
            system_prompt="You are a technical analysis expert specializing in interpreting various technical indicators.",
            json_output=True
        )

    def coordinate_strategy(
        self,
        market_context: Dict[str, Any]
    ) -> Dict[str, str]:
        """
        Coordinator decides analysis strategy

        Args:
            market_context: Market environment information

        Returns:
            Strategy decision
        """
        prompt = f"""Based on the current market environment, decide the execution order of technical analysis and sentiment analysis:

Market environment:
{json.dumps(market_context, indent=2, ensure_ascii=False)}

Please return decision in JSON format:
{{
  "priority": "technical_first/sentiment_first/parallel",
  "reason": "Reason for choosing this strategy"
}}
"""
        return self.generate_report(
            prompt,
            system_prompt="You are an analysis coordinator responsible for deciding the execution order of technical and sentiment analysis.",
            json_output=True
        )

    def fuse_signals(
        self,
        technical: Dict[str, Any],
        sentiment: Dict[str, Any],
        fundamental: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Fuse multi-dimensional signals to make investment decisions

        Args:
            technical: Technical analysis results
            sentiment: Sentiment analysis results
            fundamental: Fundamental data

        Returns:
            Investment decision
        """
        prompt = f"""Synthesize the following multi-dimensional analysis to make investment decisions:

Technical analysis:
{json.dumps(technical, indent=2, ensure_ascii=False)}

Sentiment analysis:
{json.dumps(sentiment, indent=2, ensure_ascii=False)}

Fundamental data:
{json.dumps(fundamental, indent=2, ensure_ascii=False)}

Please return investment decision in JSON format:
{{
  "action": "STRONG_BUY/BUY/HOLD/SELL/STRONG_SELL",
  "position": "Suggested position percentage (0-100)",
  "reasoning": "Comprehensive analysis reasoning",
  "risk_warning": "Risk warning"
}}
"""
        return self.generate_report(
            prompt,
            system_prompt="You are an investment decision-maker responsible for synthesizing technical, sentiment, and fundamental analysis to make final investment decisions.",
            json_output=True
        )
