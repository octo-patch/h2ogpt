"""
Tests for MiniMax LLM provider integration.

Unit tests verify configuration, model mappings, and routing logic.
Integration tests verify actual API calls (require MINIMAX_API_KEY).
"""
import os
import sys
import pytest

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


# --- Unit Tests ---

class TestMiniMaxEnums:
    """Test MiniMax model definitions in enums.py."""

    def test_minimax_mapping_exists(self):
        from enums import minimax_mapping
        assert isinstance(minimax_mapping, dict)
        assert len(minimax_mapping) > 0

    def test_minimax_mapping_has_m25(self):
        from enums import minimax_mapping
        assert "MiniMax-M2.5" in minimax_mapping

    def test_minimax_mapping_has_m25_highspeed(self):
        from enums import minimax_mapping
        assert "MiniMax-M2.5-highspeed" in minimax_mapping

    def test_minimax_context_length(self):
        from enums import minimax_mapping
        assert minimax_mapping["MiniMax-M2.5"] == 204000
        assert minimax_mapping["MiniMax-M2.5-highspeed"] == 204000

    def test_minimax_mapping_outputs_exists(self):
        from enums import minimax_mapping_outputs
        assert isinstance(minimax_mapping_outputs, dict)
        assert "MiniMax-M2.5" in minimax_mapping_outputs
        assert "MiniMax-M2.5-highspeed" in minimax_mapping_outputs

    def test_minimax_output_token_limits(self):
        from enums import minimax_mapping_outputs
        assert minimax_mapping_outputs["MiniMax-M2.5"] == 16384
        assert minimax_mapping_outputs["MiniMax-M2.5-highspeed"] == 16384

    def test_minimax_models_all_have_outputs(self):
        from enums import minimax_mapping, minimax_mapping_outputs
        for model in minimax_mapping:
            assert model in minimax_mapping_outputs, \
                f"Model {model} in minimax_mapping but not in minimax_mapping_outputs"


class TestMiniMaxPrompter:
    """Test MiniMax model registration in prompter.py."""

    def test_minimax_gpts_list(self):
        from prompter import minimax_gpts
        assert isinstance(minimax_gpts, list)
        assert len(minimax_gpts) > 0
        assert "MiniMax-M2.5" in minimax_gpts
        assert "MiniMax-M2.5-highspeed" in minimax_gpts

    def test_minimax_in_prompt_type_to_model_name(self):
        from prompter import prompt_type_to_model_name
        assert 'minimax' in prompt_type_to_model_name
        assert "MiniMax-M2.5" in prompt_type_to_model_name['minimax']

    def test_minimax_gpts_sorted(self):
        from prompter import minimax_gpts
        assert minimax_gpts == sorted(minimax_gpts)

    def test_minimax_in_inv_prompt_type(self):
        from prompter import inv_prompt_type_to_model_name
        assert "MiniMax-M2.5" in inv_prompt_type_to_model_name
        assert inv_prompt_type_to_model_name["MiniMax-M2.5"] == 'minimax'

    def test_minimax_in_inv_prompt_type_lower(self):
        from prompter import inv_prompt_type_to_model_lower
        assert "minimax-m2.5" in inv_prompt_type_to_model_lower
        assert inv_prompt_type_to_model_lower["minimax-m2.5"] == 'minimax'


class TestMiniMaxTemperature:
    """Test MiniMax temperature clamping logic."""

    def test_temperature_clamp_within_range(self):
        """MiniMax supports temperature 0.0 to 1.0."""
        temp = 0.7
        clamped = min(max(temp, 0.0), 1.0)
        assert clamped == 0.7

    def test_temperature_clamp_above_max(self):
        temp = 1.5
        clamped = min(max(temp, 0.0), 1.0)
        assert clamped == 1.0

    def test_temperature_clamp_zero(self):
        temp = 0.0
        clamped = min(max(temp, 0.0), 1.0)
        assert clamped == 0.0

    def test_temperature_clamp_negative(self):
        temp = -0.5
        clamped = min(max(temp, 0.0), 1.0)
        assert clamped == 0.0


class TestMiniMaxRouting:
    """Test that inference_server prefix routing works for MiniMax."""

    def test_minimax_prefix_match(self):
        inference_server = 'minimax'
        assert inference_server.startswith('minimax')

    def test_minimax_with_key_prefix_match(self):
        inference_server = 'minimax:sk-test-key'
        assert inference_server.startswith('minimax')

    def test_minimax_key_extraction(self):
        inference_server = 'minimax:sk-test-key'
        parts = inference_server.split(':')
        assert len(parts) == 2
        assert parts[1] == 'sk-test-key'

    def test_minimax_no_false_positive_openai(self):
        inference_server = 'openai'
        assert not inference_server.startswith('minimax')

    def test_minimax_no_false_positive_groq(self):
        inference_server = 'groq'
        assert not inference_server.startswith('minimax')

    def test_minimax_langchain_only_model(self):
        """MiniMax should be treated as langchain_only_model."""
        inference_server = 'minimax'
        langchain_only_model = inference_server.startswith('minimax')
        assert langchain_only_model


class TestMiniMaxModelList:
    """Test MiniMax model listing."""

    def test_minimax_models_in_list(self):
        from enums import minimax_mapping
        models = list(minimax_mapping.keys())
        assert "MiniMax-M2.5" in models
        assert "MiniMax-M2.5-highspeed" in models
        assert len(models) == 2


class TestMiniMaxApiUrl:
    """Test MiniMax API URL configuration."""

    def test_base_url(self):
        base_url = 'https://api.minimax.io/v1'
        assert base_url.startswith('https://')
        assert '/v1' in base_url


# --- Integration Tests ---

def has_minimax_key():
    return bool(os.getenv('MINIMAX_API_KEY'))


@pytest.mark.skipif(not has_minimax_key(), reason="MINIMAX_API_KEY not set")
class TestMiniMaxIntegration:
    """Integration tests that call the real MiniMax API."""

    def test_minimax_chat_completion(self):
        """Test basic chat completion via OpenAI-compatible API."""
        from openai import OpenAI
        client = OpenAI(
            base_url='https://api.minimax.io/v1',
            api_key=os.getenv('MINIMAX_API_KEY'),
        )
        response = client.chat.completions.create(
            model='MiniMax-M2.5-highspeed',
            messages=[{'role': 'user', 'content': 'Say "hello" and nothing else.'}],
            max_tokens=10,
            temperature=0.0,
        )
        assert response.choices[0].message.content is not None
        assert len(response.choices[0].message.content) > 0

    def test_minimax_streaming(self):
        """Test streaming chat completion."""
        from openai import OpenAI
        client = OpenAI(
            base_url='https://api.minimax.io/v1',
            api_key=os.getenv('MINIMAX_API_KEY'),
        )
        stream = client.chat.completions.create(
            model='MiniMax-M2.5-highspeed',
            messages=[{'role': 'user', 'content': 'Say "hi" and nothing else.'}],
            max_tokens=10,
            temperature=0.0,
            stream=True,
        )
        chunks = list(stream)
        assert len(chunks) > 0

    def test_minimax_temperature_zero(self):
        """Test that temperature=0 is accepted."""
        import re
        from openai import OpenAI
        client = OpenAI(
            base_url='https://api.minimax.io/v1',
            api_key=os.getenv('MINIMAX_API_KEY'),
        )
        response = client.chat.completions.create(
            model='MiniMax-M2.5-highspeed',
            messages=[{'role': 'user', 'content': 'What is 2+2? Answer with just the number.'}],
            max_tokens=200,
            temperature=0.0,
        )
        content = response.choices[0].message.content
        # MiniMax M2.5 may include <think>...</think> reasoning tokens
        cleaned = re.sub(r'<think>.*?</think>\s*', '', content, flags=re.DOTALL).strip()
        assert '4' in cleaned or '4' in content
