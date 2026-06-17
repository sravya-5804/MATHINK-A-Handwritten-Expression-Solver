from sympy.parsing.sympy_parser import parse_expr
from sympy.core.numbers import Float, ComplexInfinity
from calculator.utils.pipeline import Pipe
import re
import math

class StepByStepEvaluator(Pipe):
    """
    Step-by-step evaluator that breaks down expressions following BODMAS rule.
    Handles trigonometric functions (sin, cos, tan), logarithms (ln, log), 
    and other mathematical functions.
    
    BODMAS: Brackets, Orders, Division/Multiplication, Addition/Subtraction
    """
    
    def __init__(self):
        super().__init__()
        self.steps = []
    
    def exec(self, arg=None):
        """Pipeline execution (maintains interface compatibility)"""
        if arg:
            return self.evaluate_stepwise(arg)
        return None
    
    def evaluate_stepwise(self, expression_string):
        """
        Evaluate expression step by step following BODMAS rule
        Handles functions like sin(), cos(), ln(), sqrt(), etc.
        
        Example: "7 + sin(3) + 1 + ln(7)"
        Step 1: Original Expression → 7 + sin(3) + 1 + ln(7)
        Step 2: Evaluate sin(3) → sin(3) = 0.141
        Step 3: Expression becomes → 7 + 0.141 + 1 + ln(7)
        Step 4: Evaluate ln(7) → ln(7) = 1.946
        Step 5: Expression becomes → 7 + 0.141 + 1 + 1.946
        Step 6: Add 7 + 0.141 → 7.141
        Step 7: Add 7.141 + 1 → 8.141
        Step 8: Add 8.141 + 1.946 → 10.087
        Step 9: Final Answer → 10.087
        
        Args:
            expression_string: Mathematical expression as string
            
        Returns:
            dict with steps and final answer
        """
        self.steps = []
        
        try:
            # Step 1: Show original expression
            original_expr = expression_string.strip()
            # -----------------------------
            # HANDLE EQUATIONS FIRST
            # -----------------------------
            if "=" in original_expr:
                try:
                    import sympy as sp
                    x = sp.Symbol('x')

                    parts = original_expr.split("=")
                    if len(parts) != 2:
                        raise ValueError("Malformed equation")

                    left_str, right_str = parts[0].strip(), parts[1].strip()
                    left_expr  = sp.sympify(left_str)
                    right_expr = sp.sympify(right_str)
                    equation_expr = left_expr - right_expr

                    self.steps.append({
                        'step_number': len(self.steps) + 1,
                        'description': 'Original Equation',
                        'expression': original_expr,
                        'explanation': ''
                    })

                    self.steps.append({
                        'step_number': len(self.steps) + 1,
                        'description': 'Move all terms to one side',
                        'expression': str(equation_expr) + " = 0",
                        'explanation': ''
                    })

                    # -------------------------------------------------------
                    # Detect rational equation (fraction with x in denominator)
                    # -------------------------------------------------------
                    is_rational = '/' in left_str or '/' in right_str

                    if is_rational:
                        # Get numerator and denominator after cancellation
                        numer, denom = sp.fraction(sp.cancel(equation_expr))
                        numer_expanded = sp.expand(numer)

                        self.steps.append({
                            'step_number': len(self.steps) + 1,
                            'description': 'Multiply both sides by denominator',
                            'expression': f"Numerator: {numer_expanded} = 0",
                            'explanation': 'Cross-multiply to remove fraction'
                        })

                        self.steps.append({
                            'step_number': len(self.steps) + 1,
                            'description': 'Denominator (excluded values)',
                            'expression': f"{denom} ≠ 0",
                            'explanation': 'Values that make denominator zero are excluded'
                        })

                        # Solve numerator
                        raw_roots = sp.solve(numer_expanded, x)

                        self.steps.append({
                            'step_number': len(self.steps) + 1,
                            'description': 'Solve Numerator = 0',
                            'expression': str(raw_roots),
                            'explanation': ''
                        })

                        # Remove extraneous roots (make denominator = 0)
                        excluded = sp.solve(denom, x)
                        valid_roots = [r for r in raw_roots if r not in excluded]

                        if excluded:
                            self.steps.append({
                                'step_number': len(self.steps) + 1,
                                'description': 'Remove extraneous roots',
                                'expression': f"Excluded: {excluded}  →  Valid: {valid_roots}",
                                'explanation': 'Roots that make denominator 0 are rejected'
                            })

                        decimal_roots = [sp.N(r, 6) for r in valid_roots]

                    else:
                        # -------------------------------------------------------
                        # Polynomial / transcendental equation
                        # -------------------------------------------------------
                        # Try polynomial path first for nice quadratic steps
                        try:
                            poly = sp.Poly(equation_expr, x)

                            if poly.degree() == 2:
                                a, b, c = poly.all_coeffs()
                                D = b**2 - 4*a*c

                                self.steps.append({
                                    'step_number': len(self.steps) + 1,
                                    'description': 'Quadratic Formula',
                                    'expression': f"a={a}, b={b}, c={c}",
                                    'explanation': ''
                                })

                                self.steps.append({
                                    'step_number': len(self.steps) + 1,
                                    'description': 'Discriminant',
                                    'expression': f"D = b² - 4ac = {D}",
                                    'explanation': ''
                                })

                            # Try factorization
                            try:
                                factored = sp.factor(equation_expr)
                                if factored != equation_expr:
                                    self.steps.append({
                                        'step_number': len(self.steps) + 1,
                                        'description': 'Factorized Form',
                                        'expression': str(factored) + " = 0",
                                        'explanation': ''
                                    })
                            except Exception:
                                pass

                            roots = poly.all_roots()
                            decimal_roots = [sp.N(r, 6) for r in roots]

                        except Exception:
                            # Transcendental: TIER1 solveset, TIER2 sp.solve, TIER3 numerical
                            self.steps.append({
                                'step_number': len(self.steps) + 1,
                                'description': 'Transcendental equation detected',
                                'expression': 'Using symbolic + numerical solver',
                                'explanation': ''
                            })

                            roots = []

                            # TIER 1: solveset
                            try:
                                solution_set = sp.solveset(equation_expr, x, domain=sp.S.Complexes)
                                if isinstance(solution_set, sp.sets.FiniteSet):
                                    roots = list(solution_set)
                            except Exception:
                                pass

                            # TIER 2: sp.solve
                            if not roots:
                                try:
                                    roots = sp.solve(equation_expr, x)
                                except Exception:
                                    pass

                            # TIER 3: numerical — scan starting points -20 to +20
                            if not roots:
                                self.steps.append({
                                    'step_number': len(self.steps) + 1,
                                    'description': 'Symbolic solver failed — using numerical method',
                                    'expression': 'Searching for real roots numerically...',
                                    'explanation': ''
                                })
                                found = []
                                for pt in range(-20, 21):
                                    try:
                                        root = sp.nsolve(equation_expr, x, pt, tol=1e-8, maxsteps=200)
                                        r_float = round(float(sp.re(root.evalf())), 6)
                                        if not any(abs(r_float - f) < 1e-4 for f in found):
                                            check = abs(float(equation_expr.subs(x, r_float).evalf()))
                                            if check < 1e-3:
                                                found.append(r_float)
                                    except Exception:
                                        continue
                                roots = [sp.Float(r, 6) for r in sorted(found)]
                                self.steps.append({
                                    'step_number': len(self.steps) + 1,
                                    'description': 'Numerical roots found',
                                    'expression': str(roots),
                                    'explanation': ''
                                })

                            decimal_roots = [sp.N(r, 6) for r in roots]

                    self.steps.append({
                        'step_number': len(self.steps) + 1,
                        'description': 'Exact Roots',
                        'expression': str([sp.N(r, 6) for r in (valid_roots if is_rational else roots)]),
                        'explanation': ''
                    })

                    self.steps.append({
                        'step_number': len(self.steps) + 1,
                        'description': 'Decimal Roots',
                        'expression': str(decimal_roots),
                        'explanation': ''
                    })

                    self.steps.append({
                        'step_number': len(self.steps) + 1,
                        'description': 'Final Answer',
                        'expression': str(decimal_roots),
                        'explanation': ''
                    })

                    return {
                        'original': expression_string,
                        'steps': self.steps,
                        'final_answer': str(decimal_roots),
                        'success': True,
                        'error': None
                    }

                except Exception as e:
                    return {
                        'original': expression_string,
                        'steps': self.steps,
                        'final_answer': "?",
                        'success': False,
                        'error': str(e)
                    }
            self.steps.append({
                'step_number': len(self.steps) + 1,
                'description': 'Original Expression',
                'expression': original_expr,
                'explanation': ''
            })
            
            # Step 2: Apply normalization (same as original Evaluator)
            expr = original_expr
            expr = expr.replace("times", "*")
            expr = expr.replace("div", "/")
            
            if len(expr) == 0:
                return {
                    'original': expression_string,
                    'steps': self.steps,
                    'final_answer': "",
                    'success': True,
                    'error': None
                }
            
            if expr[-1] == "=":
                expr = expr[0:len(expr)-1]
            
            expr = expr.replace("=", "==")
            expr = expr.replace(")(", ")*(")
            expr = expr.replace("^", "**")
            
            # Show normalized expression if different
            if expr != original_expr:
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': 'Normalized Expression',
                    'expression': expr,
                    'explanation': 'Applied formatting rules'
                })
            
            # Step 3: Evaluate functions and break down expression
            current_expr = self._solve_step_by_step(expr)
            
            # Step 4: Final evaluation
            parsed = parse_expr(current_expr)
            evaluated = parsed.evalf() if not isinstance(parsed, bool) else parsed
            
            if type(evaluated) == Float:
                final_result = "%g"%(evaluated)
            elif type(evaluated) == ComplexInfinity:
                final_result = "div/0!"
            else:
                final_result = str(evaluated)
            
            # Add final answer step
            self.steps.append({
                'step_number': len(self.steps) + 1,
                'description': 'Final Answer',
                'expression': str(final_result),
                'explanation': ''
            })
            
            return {
                'original': expression_string,
                'steps': self.steps,
                'final_answer': str(final_result),
                'success': True,
                'error': None
            }
        
        except Exception as e:
            return {
                'original': expression_string,
                'steps': self.steps,
                'final_answer': "?",
                'success': False,
                'error': str(e)
            }
    
    def _solve_step_by_step(self, expr):
        """
        Solve expression step by step following BODMAS rule:
        1. Functions (sin, cos, tan, ln, log, sqrt, etc.)
        2. Exponents (powers)
        3. Division and Multiplication (left to right)
        4. Addition and Subtraction (left to right)
        """
        current = expr
        max_iterations = 50
        
        # Step 1: Handle Functions first (sin, cos, tan, ln, log, sqrt, etc.)
        current = self._evaluate_functions(current)
        
        # Step 2: Handle Multiplication and Division (BODMAS)
        current = self._evaluate_multiply_divide(current)
        
        # Step 3: Handle Addition and Subtraction (left to right)
        current = self._evaluate_add_subtract(current)
        
        return current
    
    def _evaluate_functions(self, expr):
        """Evaluate mathematical functions: sin, cos, tan, ln, log, sqrt, abs, exp"""
        current = expr
        max_iterations = 20
        iteration = 0
        
        functions = {
            'sin': ('sin', lambda x: math.sin(math.radians(x))),  # Convert degrees to radians
            'cos': ('cos', lambda x: math.cos(math.radians(x))),
            'tan': ('tan', lambda x: math.tan(math.radians(x))),
            'ln': ('ln', lambda x: math.log(x)),
            'log': ('log', lambda x: math.log10(x)),
            'sqrt': ('sqrt', lambda x: math.sqrt(x)),
            'abs': ('abs', lambda x: abs(x)),
            'exp': ('exp', lambda x: math.exp(x)),
        }
        
        while iteration < max_iterations:
            iteration += 1
            found = False
            
            for func_name, (display_name, func) in functions.items():
                # Pattern captures optional coefficient before function: e.g. 3sqrt(7) or 2*sin(30)
                pattern = rf'(\d+\.?\d*)?\*?{func_name}\s*\(\s*(-?\d+\.?\d*)\s*\)'
                match = re.search(pattern, current)
                
                if match:
                    found = True
                    coeff_str = match.group(1)   # e.g. '3' or None
                    arg_str   = match.group(2)   # e.g. '7'
                    arg = float(arg_str)
                    
                    try:
                        func_result = func(arg)

                        if coeff_str:
                            coeff = float(coeff_str)
                            result = coeff * func_result
                            result_str = f"{result:.3f}"

                            # Show coefficient × function step
                            self.steps.append({
                                'step_number': len(self.steps) + 1,
                                'description': f'Evaluate {coeff_str} × {display_name}({arg_str})',
                                'expression': f'{display_name}({arg_str}) = {func_result:.3f},  {coeff_str} × {func_result:.3f} = {result_str}',
                                'explanation': f'{coeff_str} × {display_name}({arg_str}) = {result_str}'
                            })
                        else:
                            result = func_result
                            result_str = f"{result:.3f}"

                            self.steps.append({
                                'step_number': len(self.steps) + 1,
                                'description': f'Evaluate {display_name}({arg_str})',
                                'expression': f'{display_name}({arg_str}) = {result_str}',
                                'explanation': f'{display_name}({arg_str}) = {result_str}'
                            })
                        
                        # Replace the full match (including coefficient) with result
                        new_expr = current[:match.start()] + result_str + current[match.end():]
                        
                        # Show updated expression
                        self.steps.append({
                            'step_number': len(self.steps) + 1,
                            'description': 'Expression becomes',
                            'expression': new_expr,
                            'explanation': ''
                        })
                        
                        current = new_expr
                    except Exception as e:
                        pass
                    break
            
            if not found:
                break
        
        return current
    
    def _evaluate_multiply_divide(self, expr):
        """Handle Multiplication and Division (left to right, BODMAS rule)"""
        current = expr
        max_iterations = 20
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            
            # Try multiplication first
            pattern = r'(\d+\.?\d*)\s*\*\s*(\d+\.?\d*)'
            match = re.search(pattern, current)
            
            if match:
                num1_str = match.group(1)
                num2_str = match.group(2)
                
                num1 = float(num1_str)
                num2 = float(num2_str)
                result = num1 * num2
                result_str = f"{result:.3f}" if result != int(result) else str(int(result))
                
                # Show the operation
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': f'Multiply: {num1_str} * {num2_str}',
                    'expression': f'{num1_str} * {num2_str} = {result_str}',
                    'explanation': f'{num1_str} * {num2_str} = {result_str}'
                })
                
                # Replace in expression
                new_expr = current[:match.start()] + result_str + current[match.end():]
                
                # Show updated expression
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': 'Expression becomes',
                    'expression': new_expr,
                    'explanation': ''
                })
                
                current = new_expr
                continue
            
            # Try division
            pattern = r'(\d+\.?\d*)\s*/\s*(\d+\.?\d*)'
            match = re.search(pattern, current)
            
            if match:
                num1_str = match.group(1)
                num2_str = match.group(2)
                
                num1 = float(num1_str)
                num2 = float(num2_str)
                
                if num2 == 0:
                    result_str = "div/0!"
                else:
                    result = num1 / num2
                    result_str = f"{result:.3f}" if result != int(result) else str(int(result))
                
                # Show the operation
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': f'Divide: {num1_str} / {num2_str}',
                    'expression': f'{num1_str} / {num2_str} = {result_str}',
                    'explanation': f'{num1_str} / {num2_str} = {result_str}'
                })
                
                # Replace in expression
                new_expr = current[:match.start()] + result_str + current[match.end():]
                
                # Show updated expression
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': 'Expression becomes',
                    'expression': new_expr,
                    'explanation': ''
                })
                
                current = new_expr
                continue
            
            break
        
        return current
    
    def _evaluate_add_subtract(self, expr):
        """Handle Addition and Subtraction (left to right)"""
        current = expr
        max_iterations = 20
        iteration = 0
        
        while iteration < max_iterations:
            iteration += 1
            
            # Try addition first
            pattern = r'(\d+\.?\d*)\s*\+\s*(\d+\.?\d*)'
            match = re.search(pattern, current)
            
            if match:
                num1_str = match.group(1)
                num2_str = match.group(2)
                
                num1 = float(num1_str)
                num2 = float(num2_str)
                result = num1 + num2
                result_str = f"{result:.3f}" if result != int(result) else str(int(result))
                
                # Show the operation
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': f'Add: {num1_str} + {num2_str}',
                    'expression': f'{num1_str} + {num2_str} = {result_str}',
                    'explanation': f'{num1_str} + {num2_str} = {result_str}'
                })
                
                # Replace in expression
                new_expr = current[:match.start()] + result_str + current[match.end():]
                
                # Show updated expression
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': 'Expression becomes',
                    'expression': new_expr,
                    'explanation': ''
                })
                
                current = new_expr
                continue
            
            # Try subtraction
            pattern = r'(\d+\.?\d*)\s*-\s*(\d+\.?\d*)'
            match = re.search(pattern, current)
            
            if match:
                num1_str = match.group(1)
                num2_str = match.group(2)
                
                num1 = float(num1_str)
                num2 = float(num2_str)
                result = num1 - num2
                result_str = f"{result:.3f}" if result != int(result) else str(int(result))
                
                # Show the operation
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': f'Subtract: {num1_str} - {num2_str}',
                    'expression': f'{num1_str} - {num2_str} = {result_str}',
                    'explanation': f'{num1_str} - {num2_str} = {result_str}'
                })
                
                # Replace in expression
                new_expr = current[:match.start()] + result_str + current[match.end():]
                
                # Show updated expression
                self.steps.append({
                    'step_number': len(self.steps) + 1,
                    'description': 'Expression becomes',
                    'expression': new_expr,
                    'explanation': ''
                })
                
                current = new_expr
                continue
            
            break
        
        return current