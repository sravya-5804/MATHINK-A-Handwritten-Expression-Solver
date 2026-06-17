import argparse
import re
from os import listdir
from os.path import isdir, basename, isfile, join
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
import tempfile
import os
import math
import sympy as sp
from calculator.utils.expression_utils import insert_implicit_multiplication, fix_variable_x
from calculator.core.step_by_step_evaluator import StepByStepEvaluator

# ==========================================================
# IMAGE PREPROCESSOR
# ==========================================================

class ImageProcessor:

    @staticmethod
    def process_for_model_from_array(img_array, target_height=384):

        import cv2
        import numpy as np

        # 1️⃣ Convert to grayscale
        gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

        # 2️⃣ Remove lighting differences
        background = cv2.GaussianBlur(gray, (41,41), 0)
        normalized = cv2.divide(gray, background, scale=255)

        # 3️⃣ Slight blur to remove camera noise
        blur = cv2.GaussianBlur(normalized,(3,3),0)

        # 4️⃣ Otsu threshold (best for handwriting)
        _, binary = cv2.threshold(
            blur,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )

        # 5️⃣ Preserve thin strokes (important for fraction lines)
        kernel = np.ones((2,2),np.uint8)
        binary = cv2.dilate(binary,kernel,iterations=1)

        # 6️⃣ Remove very small noise
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary)

        clean = np.zeros(binary.shape,dtype=np.uint8)

        for i in range(1,num_labels):
            area = stats[i,cv2.CC_STAT_AREA]

            if area > 60:
                clean[labels==i] = 255

        # 7️⃣ Find bounding box
        coords = cv2.findNonZero(clean)

        if coords is None:
            return None

        x,y,w,h = cv2.boundingRect(coords)

        # padding to protect radicals and superscripts
        pad_x = int(w*0.08)
        pad_y = int(h*0.35)

        cropped = clean[
            max(0,y-pad_y):y+h+pad_y,
            max(0,x-pad_x):x+w+pad_x
        ]

        # 8️⃣ Resize
        h,w = cropped.shape
        scale = target_height/h

        resized = cv2.resize(
            cropped,
            (int(w*scale),target_height),
            interpolation=cv2.INTER_CUBIC
        )

        # 9️⃣ White background
        final = 255 - resized

        return final
import re

def insert_implicit_multiplication(expression):

    import re

    # number followed by sqrt
    expression = re.sub(r'(\d)(?=sqrt)', r'\1*', expression)

    # number followed by variable
    expression = re.sub(r'(\d)(?=[a-zA-Z])', r'\1*', expression)

    # number followed by parenthesis
    expression = re.sub(r'(\d)(?=\()', r'\1*', expression)

    # closing bracket followed by number
    expression = re.sub(r'(\))(?=\d)', r'\1*', expression)

    # closing bracket followed by variable
    expression = re.sub(r'(\))(?=[a-zA-Z])', r'\1*', expression)

    # sqrt next to sqrt
    expression = re.sub(r'(sqrt\([^)]+\))(?=sqrt)', r'\1*', expression)

    return expression

def fix_variable_x(expression):
    # Convert standalone * to x
    expression = re.sub(r'(?<!\d)\*(?!\d)', 'x', expression)

    # Convert number*+ → numberx+
    expression = re.sub(r'(\d)\*(?=[+\-=])', r'\1x', expression)

    # Convert *2 → x**2
    expression = re.sub(r'\*(\d)', r'x**\1', expression)

    # Convert x2 → x**2
    expression = re.sub(r'x(\d)', r'x**\1', expression)

    return expression

# ==========================================================
# STEPWISE SOLVER (ACADEMIC BODMAS VERSION)
# ==========================================================

def stepwise_solve(expression):
    import math
    import re

    steps = []
    import sympy as sp
    x = sp.Symbol('x')

    # -------- HANDLE EQUATIONS FIRST --------
    if "=" in expression:
        steps.append("Original Expression:")
        steps.append(expression)

        expression = (
            expression
            .replace('^', '**')
            .replace('√', 'sqrt')
            .replace('×', '*')
            .replace('÷', '/')
            .replace('ln', 'log')
        )

        from calculator.utils.expression_utils import insert_implicit_multiplication, fix_variable_x
        expression = fix_variable_x(expression)
        expression = insert_implicit_multiplication(expression)

        left, right = expression.split("=")
        equation_expr = sp.sympify(left) - sp.sympify(right)

        steps.append("Move all terms to one side:")
        steps.append(str(equation_expr) + " = 0")


        poly = sp.Poly(equation_expr, x)

        degree = poly.degree()

        steps.append(f"Polynomial degree detected: {degree}")

        # Factorization step
        try:
            factored = sp.factor(equation_expr)
            steps.append("Factorized form:")
            steps.append(str(factored))
        except:
            pass

        # Solve roots
        roots = sp.solve(equation_expr, x)

        steps.append("Roots:")

        for r in roots:
            steps.append("x = " + str(r))

        decimal_roots = [sp.N(r,6) for r in roots]

        steps.append("Decimal Roots:")
        steps.append(str(decimal_roots))

        steps.append("Final Answer:")
        steps.append(str(decimal_roots))

        return steps, str(decimal_roots)

    # Step 0: Original
    original = expression
    steps.append("Original Expression:")
    steps.append(original)

    # Normalize symbols
    expression = (
        expression
        .replace('^', '**')
        .replace('√', 'sqrt')
        .replace('×', '*')
        .replace('÷', '/')
        .replace('ln', 'log')
    )


    expression = insert_implicit_multiplication(expression)
    expression = fix_variable_x(expression)

    # Safe math dictionary
    safe_dict = {
        "sqrt": math.sqrt,
        "log": math.log,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "pi": math.pi,
        "e": math.e,
        "__builtins__": {}
    }

    # -------- STEP 1: Evaluate Functions First --------
    # Match optional leading coefficient: e.g. 2*sqrt(8) or 2sqrt(8)
    func_pattern = r'(\d+\.?\d*)?\*?(sqrt|log|sin|cos|tan)\([^\)]+\)'

    while True:
        match = re.search(func_pattern, expression)
        if not match:
            break

        full_match = match.group()
        coeff_str = match.group(1)   # e.g. '2' or None
        func_name = match.group(2)   # e.g. 'sqrt'

        # Extract just the function call part (without coefficient)
        func_call = re.search(r'(sqrt|log|sin|cos|tan)\([^\)]+\)', full_match).group()

        try:
            func_value = round(eval(func_call, {"__builtins__": {}}, safe_dict), 6)

            if coeff_str:
                coeff = float(coeff_str)
                value = round(coeff * func_value, 6)
                steps.append(f"Evaluate {coeff_str}×{func_call}: {coeff_str} × {func_value} = {value}")
            else:
                value = func_value
                steps.append(f"Evaluate {func_call} = {value}")

            expression = expression.replace(full_match, str(value), 1)
            steps.append(expression)
        except:
            break

    # -------- STEP 2: Evaluate Powers --------
    power_pattern = r'(\d+\.?\d*)\s*\*\*\s*(\d+\.?\d*)'

    while True:
        match = re.search(power_pattern, expression)
        if not match:
            break

        base = float(match.group(1))
        exp = float(match.group(2))
        value = round(base ** exp, 6)

        steps.append(f"Evaluate {base}^{exp} = {value}")
        expression = expression.replace(match.group(), str(value), 1)
        steps.append(expression)

    # -------- STEP 3: Multiplication & Division --------
    md_pattern = r'(-?\d+\.?\d*)\s*([\*/])\s*(-?\d+\.?\d*)'

    while True:
        match = re.search(md_pattern, expression)
        if not match:
            break

        left = float(match.group(1))
        op = match.group(2)
        right = float(match.group(3))

        if op == '*':
            value = round(left * right, 6)
            steps.append(f"{left} × {right} = {value}")
        else:
            value = round(left / right, 6)
            steps.append(f"{left} ÷ {right} = {value}")

        expression = expression.replace(match.group(), str(value), 1)
        steps.append(expression)

    # -------- STEP 4: Addition & Subtraction --------
    as_pattern = r'(-?\d+\.?\d*)\s*([\+\-])\s*(-?\d+\.?\d*)'

    while True:
        match = re.search(as_pattern, expression)
        if not match:
            break

        left = float(match.group(1))
        op = match.group(2)
        right = float(match.group(3))

        if op == '+':
            value = round(left + right, 6)
            steps.append(f"{left} + {right} = {value}")
        else:
            value = round(left - right, 6)
            steps.append(f"{left} - {right} = {value}")

        expression = expression.replace(match.group(), str(value), 1)
        steps.append(expression)

    # -------- FINAL ANSWER --------
    try:
        final_answer = str(round(eval(original.replace('ln','log'), {"__builtins__": {}}, safe_dict), 6))
    except:
        final_answer = expression

    steps.append("Final Answer:")
    steps.append(final_answer)

    return steps, final_answer
# ==========================================================
# DEBUG IMAGE SAVE FOLDERS
# ==========================================================

UPLOAD_DEBUG_FOLDER = "debug_uploaded_images"
PROCESSED_DEBUG_FOLDER = "debug_processed_images"

os.makedirs(UPLOAD_DEBUG_FOLDER, exist_ok=True)
os.makedirs(PROCESSED_DEBUG_FOLDER, exist_ok=True)



# ==========================================================
# FLASK APP
# ==========================================================

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024
CORS(app)

calculator = None


# ==========================================================
# MAIN ENTRY
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument('-t', help='test image path')
    parser.add_argument('-m', help='model path')
    parser.add_argument('--no-graphics', action='store_const', const=True)
    parser.add_argument('--server', action='store_true')
    parser.add_argument('--port', type=int, default=5000)

    args = parser.parse_args()

    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

    from calculator.ui.gui import GUICalculatorApplication
    from calculator.core.calculator import createCalculator
    from calculator.network.models import loadClassifierModel
    from calculator.demo.visual import vevaluate

    modelPath = args.m if args.m else "recognition_model"
    calculator = createCalculator(loadClassifierModel(modelPath))

    # ==========================================================
    # UNIFIED RECOGNIZER
    # ==========================================================
    step_evaluator = StepByStepEvaluator()

    def clean_expression(expr):
        import re

        # convert uppercase X early
        expr = expr.replace('X', 'x')

        # FIX: /2 or /3 etc. at start or after ( means OCR dropped the 'x' before '^'
        # e.g. OCR gives "(/2+x)/(+1)=0" when user wrote "(x^2+x)/(x+1)=0"
        # Pattern: ( /digit  →  (x**digit
        expr = re.sub(r'\(/(\d)', r'(x**\1', expr)
        # Pattern: leading /digit (at start or after operator) → x**digit
        expr = re.sub(r'(?<![0-9a-zA-Z])/(\d)', r'x**\1', expr)

        # FIX: OCR drops 'x' from denominator "(x+1)" → "(+1)" or "(x-1)" → "(-1)"
        # Pattern: ( immediately followed by +digit or -digit → insert x
        expr = re.sub(r'\(([+\-])(\d)', r'(x\1\2', expr)

        # FIX: keep all letters so sqrt, log, sin, cos, tan, ln are not destroyed
        expr = re.sub(r'[^0-9a-zA-Z\+\-\*/\^\=\(\)\.]', '', expr)

        # fix power notation
        expr = expr.replace('^', '**')

        # remove duplicate equals
        if expr.count('=') > 1:
            expr = expr.split('=')[0] + '=' + expr.split('=')[-1]

        return expr

    def unified_recognizer(image_input):

        from PIL import Image
        from io import BytesIO
        import cv2
        import numpy as np

        from PIL import Image, ImageOps
        from io import BytesIO

        if hasattr(image_input, 'getvalue'):
            pil_image = Image.open(BytesIO(image_input.getvalue()))

        elif isinstance(image_input, bytes):

            pil_image = Image.open(BytesIO(image_input))

            # 🔥 FIX 1 — correct phone rotation
            pil_image = ImageOps.exif_transpose(pil_image)

            # 🔥 NEW — convert to grayscale for better preprocessing
            pil_image = pil_image.convert("L")

            # 🔥 convert back to RGB (OpenCV expects 3 channels later)
            pil_image = pil_image.convert("RGB")

            # 🔥 FIX 3 — resize huge camera images
            max_size = 1200

            if max(pil_image.size) > max_size:
                pil_image.thumbnail((max_size, max_size))

        else:
            pil_image = image_input
            # 🔥 ADD THESE LINES HERE
            from PIL import ImageOps

            # Fix phone rotation
            pil_image = ImageOps.exif_transpose(pil_image)

            # Ensure RGB format
            pil_image = pil_image.convert("RGB")

            # Resize very large phone photos
            max_size = 1200
            if max(pil_image.size) > max_size:
                pil_image.thumbnail((max_size, max_size))
        open_cv_image = np.array(pil_image)
        open_cv_image = cv2.cvtColor(open_cv_image, cv2.COLOR_RGB2BGR)


        processed = ImageProcessor.process_for_model_from_array(open_cv_image)
        # --------------------------------------------------
        # SAVE PREPROCESSED IMAGE
        # --------------------------------------------------

        import time
        timestamp = int(time.time() * 1000)

        processed_debug_path = os.path.join(
            PROCESSED_DEBUG_FOLDER,
            f"processed_{timestamp}.png"
        )

        import cv2
        cv2.imwrite(processed_debug_path, processed)

        print(f"🧠 Saved processed image: {processed_debug_path}")
        if processed is None:
            return ("Error", "Error")

        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as f:
            cv2.imwrite(f.name, processed)
            temp_path = f.name

        try:
            result = calculator.calculate(temp_path)

            # Extract expression safely
            if isinstance(result[0], tuple):
                expression = result[0][0]
                original_answer = result[0][1]
            else:
                expression = result[0]
                original_answer = result[1]

            expr = clean_expression(str(expression))

            # --------------------------------------------------
            # ONLY SOLVE IF "=" EXISTS
            # --------------------------------------------------
            import re

            # --------------------------------------------------
            # ONLY SOLVE IF "=" EXISTS
            # --------------------------------------------------
            if "=" in expr:

                expr = (
                    expr
                    .replace('^', '**')
                    .replace('√', 'sqrt')
                    .replace('×', '*')
                    .replace('÷', '/')
                    .replace('ln', 'log')
                )

                # 🔥 Fix implicit multiplication
                expr = insert_implicit_multiplication(expr)
                expr = fix_variable_x(expr)

                # 🔥 CRITICAL FIX FOR 3x, 2x, x2
                expr = expr.replace('xx', 'x*x')
                expr = re.sub(r'x(\d)', r'x**\1', expr)
                expr = re.sub(r'(\d)x', r'\1*x', expr)

                x = sp.Symbol('x')

                try:
                    parts = expr.split('=')

                    if len(parts) != 2:
                        return (expr, "Error")

                    left, right = parts
                    equation_expr = sp.sympify(left) - sp.sympify(right)

                    # -----------------------------------------------
                    # TIER 1: solveset (handles rational + simple transcendental)
                    # TIER 2: sp.solve fallback
                    # TIER 3: numerical solve (for complex transcendental like
                    #          log(x^3+x+1)/(x^2+3)=1 that can't be solved symbolically)
                    # -----------------------------------------------

                    def filter_extraneous(roots_list, left_sympified):
                        valid = []
                        for r in roots_list:
                            try:
                                val = left_sympified.subs(x, r)
                                if val not in (sp.zoo, sp.nan) and not val.has(sp.zoo, sp.nan):
                                    valid.append(r)
                            except Exception:
                                valid.append(r)
                        return valid if valid else roots_list

                    def numerical_solve(eq_expr):
                        found = []
                        search_points = list(range(-20, 21))
                        for pt in search_points:
                            try:
                                root = sp.nsolve(eq_expr, x, pt, tol=1e-8, maxsteps=200)
                                r_float = float(sp.re(root.evalf()))
                                r_rounded = round(r_float, 6)
                                if not any(abs(r_rounded - f) < 1e-4 for f in found):
                                    check = abs(float(eq_expr.subs(x, r_rounded).evalf()))
                                    if check < 1e-3:
                                        found.append(r_rounded)
                            except Exception:
                                continue
                        return sorted(found)

                    left_sym = sp.sympify(left)
                    decimal_roots = None

                    # TIER 1: solveset
                    try:
                        solution_set = sp.solveset(equation_expr, x, domain=sp.S.Complexes)
                        if isinstance(solution_set, sp.sets.FiniteSet):
                            roots = filter_extraneous(list(solution_set), left_sym)
                            decimal_roots = [sp.N(r, 6) for r in roots]
                    except Exception:
                        pass

                    # TIER 2: sp.solve
                    if not decimal_roots:
                        try:
                            roots = sp.solve(equation_expr, x)
                            if roots:
                                roots = filter_extraneous(roots, left_sym)
                                decimal_roots = [sp.N(r, 6) for r in roots]
                        except Exception:
                            pass

                    # TIER 3: numerical solve
                    if not decimal_roots:
                        print("Falling back to numerical solver...")
                        num_roots = numerical_solve(equation_expr)
                        if num_roots:
                            decimal_roots = [sp.Float(r, 6) for r in num_roots]
                        else:
                            return (expr, "No real solution found")

                    return (expr, str(decimal_roots))

                except Exception as e:
                    print("Equation solve error:", e)
                    return (expr, "Error")

            # --------------------------------------------------
            # OTHERWISE KEEP NORMAL CALCULATOR RESULT
            # but also properly evaluate pure expressions like sqrt(50)+2*sqrt(8)
            # --------------------------------------------------
            else:
                expr_eval = (
                    str(expression)
                    .replace('^', '**')
                    .replace('√', 'sqrt')
                    .replace('×', '*')
                    .replace('÷', '/')
                    .replace('ln', 'log')
                )
                expr_eval = insert_implicit_multiplication(expr_eval)

                try:
                    sym_result = sp.sympify(expr_eval)
                    numeric = sp.N(sp.simplify(sym_result), 6)
                    return (str(expression), str(numeric))
                except Exception:
                    # if sympy fails, fall back to original calculator answer
                    return str(expression), str(original_answer)

        finally:
            os.unlink(temp_path)


    # ==========================================================
    # API ROUTES
    # ==========================================================

    @app.route('/api/canvas/recognize', methods=['POST'])
    def recognize():

        file = request.files.get('image')

        if not file:
            return jsonify(success=False, error="No image"), 400

        # --------------------------------------------------
        # SAVE ORIGINAL IMAGE (FROM ANDROID / NGROK)
        # --------------------------------------------------

        import time

        timestamp = int(time.time() * 1000)

        original_path = os.path.join(
            UPLOAD_DEBUG_FOLDER,
            f"upload_{timestamp}.png"
        )

        file.save(original_path)

        print(f"📥 Saved uploaded image: {original_path}")

        # --------------------------------------------------
        # RUN RECOGNIZER
        # --------------------------------------------------

        with open(original_path, "rb") as f:
            image_bytes = f.read()

        expression, answer = unified_recognizer(image_bytes)

        return jsonify(
            success=True,
            text=f"{expression} = {answer}",
            expression=expression,
            answer=answer,
            error=None
        )
        if not file:
            return jsonify(success=False, error="No image"), 400

        expression, answer = unified_recognizer(file.read())

        return jsonify(
            success=True,
            text=f"{expression} = {answer}",
            expression=expression,
            answer=answer,
            error=None
        )

    @app.route('/api/evaluate', methods=['POST'])
    def evaluate():
        try:
            data = request.json
            expression = data.get("expression", "").strip()

        # -----------------------------
        # Normalize symbols
        # -----------------------------
            expr = (
                expression
                .replace('^', '**')
                .replace('√', 'sqrt')
                .replace('×', '*')
                .replace('÷', '/')
                .replace('ln', 'log')
            )

        # -----------------------------
        # Insert implicit multiplication
        # -----------------------------
            

        # -----------------------------
        # Fix OCR variable mistakes (* -> x)
        # -----------------------------
            expr = insert_implicit_multiplication(expr)
            expr = fix_variable_x(expr)
            
            # expr = re.sub(r'(\d)(x)', r'\1*\2', expr)

            x = sp.Symbol('x')

        # -----------------------------
        # If equation present → solve
        # -----------------------------
            if '=' in expr:
                left, right = expr.split('=')

                equation_expr = sp.sympify(left) - sp.sympify(right)

                # FIX: use solveset first, fall back to Poly
                try:
                    solution_set = sp.solveset(equation_expr, x, domain=sp.S.Complexes)
                    if isinstance(solution_set, sp.sets.FiniteSet):
                        roots = list(solution_set)
                        decimal_roots = [sp.N(r, 6) for r in roots]
                        answer = str(decimal_roots)
                    else:
                        raise ValueError("fallback")
                except Exception:
                    poly = sp.Poly(equation_expr, x)
                    roots = poly.all_roots()
                    decimal_roots = [sp.N(r, 6) for r in roots]
                    answer = str(decimal_roots)

        # -----------------------------
        # Otherwise just evaluate
        # -----------------------------
            else:
                result = sp.sympify(expr)
                answer = str(sp.N(sp.simplify(result), 6))

            return jsonify(success=True, answer=answer, error=None)

        except Exception as e:
            return jsonify(success=False, answer=None, error=str(e))

    @app.route('/api/stepwise', methods=['POST'])
    def stepwise_api():
        try:
            data = request.get_json()
            if not data or "expression" not in data:
                return jsonify({
                    "success": False,
                    "steps": [],
                    "answer": None,
                    "error": "No expression provided"
                }), 400

            expression = data["expression"].strip()

            result = step_evaluator.evaluate_stepwise(expression)

            return jsonify({
                "success": result["success"],
                "steps": result["steps"],
                "answer": result["final_answer"],
                "error": result["error"]
            }), 200

        except Exception as e:
            return jsonify({
                "success": False,
                "steps": [],
                "answer": None,
                "error": str(e)
            }), 500


    # ==========================================================
    # RUN MODES
    # ==========================================================

    if args.server:
        print("\n🔥 SERVER RUNNING ON http://127.0.0.1:5000 🔥\n")
        app.run(host='0.0.0.0', port=args.port, debug=False)

    elif args.t:
        testpath = args.t
        imfiles = [testpath] if not isdir(testpath) else [
            join(testpath, f) for f in listdir(testpath)
        ]

        for imfile in imfiles:
            p, e = calculator.calculate(imfile)
            print(f"\n====== {basename(imfile)} ======")
            print("Equation:", p)
            print("Answer:", e)

    else:
        print("\n🎨 LAUNCHING DESKTOP GUI\n")

        calculatorApp = GUICalculatorApplication(
            useAsync=True,
            useLatex=True,
            model_recognizer=unified_recognizer
        )

        calculatorApp.connect(unified_recognizer)
        calculatorApp.run()