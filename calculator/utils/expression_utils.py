import re

import re

import re

def insert_implicit_multiplication(expression):
    import re

    # number followed by variable
    expression = re.sub(r'(\d)(?=x)', r'\1*', expression)

    # variable followed by number (rare OCR case)
    expression = re.sub(r'(x)(?=\d)', r'\1*', expression)

    # number followed by (
    expression = re.sub(r'(\d)(?=\()', r'\1*', expression)

    # ) followed by number
    expression = re.sub(r'(\))(?=\d)', r'\1*', expression)

    # ) followed by x
    expression = re.sub(r'(\))(?=x)', r'\1*', expression)

    return expression


def fix_variable_x(expression):
    import re

    # standalone * → x
    expression = re.sub(r'(?<!\d)\*(?!\d)', 'x', expression)

    # number*+ → numberx+
    expression = re.sub(r'(\d)\*(?=[+\-=])', r'\1x', expression)

    # *2 → x**2
    expression = re.sub(r'\*(\d)', r'x**\1', expression)

    return expression