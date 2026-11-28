import unittest

from hermes_training.data import DataError
from hermes_training.training import check_training_length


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
