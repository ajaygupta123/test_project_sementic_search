import sys
import os

# Add src to path so we can import from it
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))


def test_addition():
    assert 1 + 1 == 2


def test_llm_client_imports():
    from llm_client import chat

    assert callable(chat)


# def test_openai_api_call():
#     from llm_client import chat

#     response = chat("Reply with only the word 'hello'.")
#     assert isinstance(response, str)
#     assert len(response) > 0
#     assert "hello" in response.lower()
