import unittest
from hermes_training.data import DataError
from hermes_training.qualification import prepare_backward_diagnostic


class Model:
    def __init__(self, checkpointing=True, train_child=True):
        # PEFT root can be training while the loaded base remains eval.
        self.training = True
        self.child = type('Child', (), {'training': False,
                                      'gradient_checkpointing': checkpointing})()
        self.train_child = train_child

    def train(self):
        self.training = True
        if self.train_child:
            self.child.training = True
        return self

    def named_modules(self):
        return iter([('', self), ('loaded_base', self.child)])


class DiagnosticModeTests(unittest.TestCase):
    def test_loaded_eval_child_is_made_training_before_measurement(self):
        model = Model()
        report = prepare_backward_diagnostic(model)
        self.assertTrue(model.child.training)
        self.assertTrue(report['checkpoint_modules']['loaded_base']['gradient_checkpointing'])

    def test_no_checkpointing_cannot_be_claimed_as_checkpointed_fit(self):
        with self.assertRaises(DataError):
            prepare_backward_diagnostic(Model(checkpointing=False))

    def test_outer_training_flag_alone_does_not_qualify_eval_child(self):
        with self.assertRaises(DataError):
            prepare_backward_diagnostic(Model(train_child=False))
