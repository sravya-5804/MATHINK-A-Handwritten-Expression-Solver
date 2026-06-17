import requests
import os
import re
from sympy import sympify, N

PIX2TEX_URL = "http://localhost:5000/recognize"


def check_pix2tex_server():
    try:
        r = requests.get("http://localhost:5000/health", timeout=2)
        return r.status_code == 200
    except:
        return False


def latex_to_simple_math(latex_str):
    if not latex_str:
        return ""

    print("[Pix2Tex] Raw:", latex_str)

    # 🔹 Fix pix2tex implicit fraction: frac(a)(b)
    latex_str = re.sub(
        r'frac\(([^()]*)\)\(([^()]*)\)',
        r'(\1)/(\2)',
        latex_str
    )

    # 🔹 sqrt
    latex_str = re.sub(r'sqrt\{([^}]*)\}', r'sqrt(\1)', latex_str)

    # 🔹 powers
    latex_str = re.sub(r'\^\{([^}]*)\}', r'^\1', latex_str)

    # 🔹 remove latex junk
    latex_str = latex_str.replace("\\", "")
    latex_str = latex_str.replace("{", "").replace("}", "")
    latex_str = latex_str.replace(" ", "")

    print("[Pix2Tex] Clean:", latex_str)
    return latex_str


def recognize_math_with_pix2tex(image_path):
    if not os.path.exists(image_path):
        print("[Pix2Tex] Image not found")
        return None, None

    try:
        with open(image_path, "rb") as f:
            response = requests.post(
                PIX2TEX_URL,
                files={"image": f},
                timeout=30
            )

        if response.status_code != 200:
            print("[Pix2Tex] Server error")
            return None, None

        data = response.json()
        if not data.get("success"):
            print("[Pix2Tex] OCR failed")
            return None, None

        latex_expr = data["text"]
        expr = latex_to_simple_math(latex_expr)

        try:
            ans = str(N(sympify(expr), 6))
        except Exception as e:
            print("[Pix2Tex] Eval error:", e)
            ans = "?"

        return expr, ans

    except Exception as e:
        print("[Pix2Tex] Error:", e)
        return None, None
