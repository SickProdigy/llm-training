import unittest
import importlib.util

from hermes_training.data import DataError
from hermes_training.training import check_training_length, encode_training_example


class Tokenizer:
    def __init__(self, result):
        self.result = result

    def apply_chat_template(self, messages, **kwargs):
        self.arguments = kwargs
        return self.result


class LengthTests(unittest.TestCase):
    def test_dictionary_with_two_keys_does_not_bypass_token_limit(self):
        tokenizer = Tokenizer({"input_ids": [42] * 4097, "attention_mask": [1] * 4097})
        with self.assertRaisesRegex(DataError, "exceeds training context"):
            check_training_length(tokenizer, [], [{"actual": "tools"}], 4096)
        self.assertEqual(tokenizer.arguments["tools"], [{"actual": "tools"}])
        self.assertIs(tokenizer.arguments["truncation"], False)
        self.assertIs(tokenizer.arguments["return_dict"], True)

    def test_exact_limit_is_admitted(self):
        self.assertEqual(check_training_length(Tokenizer({"input_ids": [42] * 4096}), [], [], 4096), 4096)

    def test_unexpected_tokenizer_output_fails_closed(self):
        for result in ([1, 2], {"input_ids": [[1, 2]]}, {"input_ids": []}, {"input_ids": "12"}, {}):
            with self.subTest(result=result), self.assertRaises(DataError):
                check_training_length(Tokenizer(result), [], [], 4096)


class EncodingTests(unittest.TestCase):
    def test_assistant_labels_preserve_exact_source_and_mask(self):
        messages = [{"role": "user", "content": "Use the tool"}]
        tools = [{"type": "function", "function": {"name": "identity", "parameters": {"type": "object"}}}]
        tokenizer = Tokenizer({"input_ids": [10, 11, 12, 13], "assistant_masks": [0, 0, 1, 1]})
        row = encode_training_example(tokenizer, {"messages": messages, "tools": tools}, 4, masked=True)
        self.assertEqual(row, {"input_ids": [10, 11, 12, 13], "attention_mask": [1, 1, 1, 1],
                               "labels": [-100, -100, 12, 13]})
        self.assertIs(tokenizer.arguments["tools"], tools)
        self.assertIs(tokenizer.arguments["return_assistant_tokens_mask"], True)

    def test_completion_boundary_uses_shared_prefix_not_prompt_length(self):
        class BoundaryTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return {"input_ids": [10, 11, 12, 90] if kwargs["add_generation_prompt"] else [10, 11, 12, 13, 14]}
        turn = {"prompt": [{"role": "user", "content": "task"}],
                "completion": [{"role": "assistant", "content": "answer"}], "tools": []}
        row = encode_training_example(BoundaryTokenizer(), turn, 5, masked=False)
        self.assertEqual(row["labels"], [-100, -100, -100, 13, 14])

    def test_malformed_or_missing_assistant_masks_rejected(self):
        for mask in (None, [], [0], [0, 0], [1, 1], [0, 2]):
            with self.subTest(mask=mask), self.assertRaises(DataError):
                encode_training_example(Tokenizer({"input_ids": [10, 11], "assistant_masks": mask}),
                                        {"messages": [], "tools": []}, 2, masked=True)

    @unittest.skipUnless(importlib.util.find_spec("datasets"), "Optional training dependencies not installed")
    def test_numeric_dataset_roundtrip_avoids_tool_schema_union(self):
        from datasets import Dataset
        tools = [{"name": "identity", "arguments": {}}, {"name": "issue", "arguments": {"body": "bug"}}]
        self.assertNotEqual(Dataset.from_list([{"tools": tools}])[0]["tools"], tools)
        encoded = encode_training_example(
            Tokenizer({"input_ids": [10, 11, 12], "assistant_masks": [0, 1, 1]}),
            {"messages": [], "tools": tools}, 3, masked=True)
        self.assertEqual(Dataset.from_list([encoded])[0], encoded)
