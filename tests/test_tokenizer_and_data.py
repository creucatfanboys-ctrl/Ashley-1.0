from ashley.data import record_to_text
from ashley.tokenizer import decode, encode


def test_byte_tokenizer_round_trip():
    sample = "Ashley AI — olá! 🐈"
    assert decode(encode(sample)) == sample


def test_chat_record_conversion():
    row = {"messages": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Hi there"},
    ]}
    assert record_to_text(row) == "user: Hello\nassistant: Hi there"


def test_prompt_completion_conversion():
    row = {"prompt": "Hello", "completion": "Hi"}
    assert record_to_text(row) == "user: Hello\nassistant: Hi"
