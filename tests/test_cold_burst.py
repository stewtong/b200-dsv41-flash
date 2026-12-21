import io
import unittest
from reproduce.cold_burst import consume, prepare, schedule


class TestBurst(unittest.TestCase):
    def test_stream(self):
        body = (b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n'
                b'data: {"choices":[{"delta":{"reasoning":"x"}}]}\n'
                b'data: {"choices":[{"delta":{"content":"y"}}]}\n'
                b'data: {"choices":[{"delta":{"content":"z"},"finish_reason":"length"}]}\n'
                b'data: {"usage":{"prompt_tokens":30,"completion_tokens":4,'
                b'"prompt_tokens_details":{"cached_tokens":0}}}\n')
        row = {}
        consume(io.BytesIO(body + b'data: [DONE]\n'), row, iter(range(6)).__next__)
        self.assertEqual(row, dict(first=2, last=3, end=5, finish="length",
                                   input=30, tokens=4, cached=0))
        with self.assertRaises(EOFError):
            consume(io.BytesIO(body), {}, lambda: 1)

    def test_recipe_and_order(self):
        def count(fields):
            return len(fields["messages"][0]["content"].split())
        body = prepare("example", 42, 256, 32, count)
        self.assertEqual(count(body), 256)
        self.assertEqual(body, prepare("example", 42, 256, 32, count))
        self.assertFalse(body["chat_template_kwargs"]["thinking"])
        self.assertEqual([w for _, w in schedule(6)], [8] + [1, 8, 8, 1] * 3)
