import re

from .classifier import Classifier
from .extractor import Extractor
from .parser import Parser
from .evaluator import Evaluator
from calculator.utils.pipeline import Pipeline


def normalize_functions(expr: str) -> str:
    """
    Convert implicit handwritten numeric patterns into math functions.
    """

    expr = expr.replace(" ", "")

    rules = [
        (r"510\s*\(", "sin("),   # sin
        (r"005\s*\(", "cos("),   # cos
        (r"\+00\s*\(", "tan("),  # tan
        (r"10\s*\(", "ln("),     # ln
    ]

    for pattern, replacement in rules:
        expr = re.sub(pattern, replacement, expr)

    return expr


class CalculatorCore(Pipeline):
    def __init__(self, network, extractor=None, classifier=None, parser=None, evaluator=None):
        self.network = network
        self.classifier = classifier if classifier else Classifier(self.network)
        self.extractor = extractor if extractor else Extractor(self.classifier)
        self.parser = parser if parser else Parser()
        self.evaluator = evaluator if evaluator else Evaluator()

        super().__init__(self.extractor, self.parser, self.evaluator)

    def calculate(self, img):
        # Original pipeline execution
        expr, value = self.exec(img)

        # Normalize implicit functions like 510( → sin(
        expr = normalize_functions(expr)

        # Re-evaluate after normalization
        value = self.evaluator.evaluate(expr)

        return value


def createCalculator(network):
    return CalculatorCore(network)
