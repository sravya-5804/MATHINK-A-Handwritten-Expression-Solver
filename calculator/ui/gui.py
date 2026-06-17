from PyQt5.QtWidgets import QApplication, QPushButton, QLabel, QWidget, QCheckBox, QDialog, QVBoxLayout, QTextEdit, QFileDialog
from PyQt5.QtGui import QPixmap, QPainter, QImage, QPen, QFont
from PyQt5.QtCore import Qt, QPoint, QBuffer, QThreadPool
from .worker import OnDrawAsyncWorker
from .latexLabel import LatexLabel
from sympy import sympify
from sympy.printing import latex
import io
import sys
import time
import cv2
import numpy as np
from PIL import Image
import re
import os
from calculator.utils.expression_utils import insert_implicit_multiplication, fix_variable_x
def cleanup_expression(expr: str) -> str:
    """Cleanup recognized expression for evaluation"""
    if not expr:
        return expr
    
    # Remove newlines and extra spaces
    expr = expr.replace('\n', '').replace('\r', '').strip()
    
    # Common replacements for math symbols
    replacements = {
        '√': 'sqrt(',
        'sqrt(': 'sqrt(',
        'sqrt ': 'sqrt(',
        '^': '**',
        '×': '*',
        '÷': '/',
        '−': '-',
        'π': 'pi',
    }
    
    for old, new in replacements.items():
        expr = expr.replace(old, new)
    
    # Superscript to power conversion
    superscript_map = {
        '⁰': '0', '¹': '1', '²': '2', '³': '3', '⁴': '4',
        '⁵': '5', '⁶': '6', '⁷': '7', '⁸': '8', '⁹': '9'
    }
    
    for superscript, digit in superscript_map.items():
        expr = expr.replace(superscript, f'**{digit}')
    
    # Handle written powers: "2^3" or "2 ^ 3"
    expr = re.sub(r'(\d+)\s*\^\s*(\d+)', r'\1**\2', expr)
    
    # Fix sqrt( that might be incomplete
    if 'sqrt(' in expr and expr.count('(') != expr.count(')'):
        expr += ')' * (expr.count('(') - expr.count(')'))
    
    return expr


def final_expression_cleanup(expr: str) -> str:
    """Final cleanup for expressions"""
    if not expr:
        return expr

    # Remove all question marks
    expr = expr.replace("?", "")

    # Fix leading junk
    expr = re.sub(r'^\d{2,}', lambda m: m.group(0)[-1], expr)

    # Fix power: 4^(9) → 4^9
    expr = re.sub(r'(\d+)\s*\^\s*\(\s*(\d+)\s*\)', r'\1**\2', expr)

    # Normalize sqrt
    expr = re.sub(r'sqrt\s*\(\s*(\d+)\s*\)', r'sqrt(\1)', expr)

    return expr


class StepWiseSolverWindow(QDialog):
    """Dialog window to display step-by-step solution"""
    
    def __init__(self, parent, expression, steps_result):
        super().__init__(parent)
        self.setWindowTitle("Step-wise Solution")
        self.setGeometry(100, 100, 800, 600)
        
        layout = QVBoxLayout()
        
        # Title
        title = QLabel(f"Expression: {expression}")
        title.setFont(QFont("Courier", 12, QFont.Bold))
        layout.addWidget(title)
        
        # Steps display
        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setFont(QFont("Courier", 10))
        
        # Format and display steps
        steps_text = self._format_steps(steps_result)
        self.text_edit.setText(steps_text)
        
        layout.addWidget(self.text_edit)
        self.setLayout(layout)
    
    def _format_steps(self, result):
        """Format steps for display"""
        if not result['success']:
            return f"Error: {result['error']}"
        
        text = "=" * 70 + "\n"
        text += "STEP-BY-STEP SOLUTION\n"
        text += "=" * 70 + "\n\n"
        
        for step in result['steps']:
            text += f"Step {step['step_number']}: {step['description']}\n"
            text += f"   → {step['expression']}\n"
            if step['explanation']:
                text += f"   ({step['explanation']})\n"
            text += "\n"
        
        text += "=" * 70 + "\n"
        text += f"FINAL ANSWER: {result['final_answer']}\n"
        text += "=" * 70 + "\n"
        
        return text


class ProcessedImageWindow(QDialog):
    """Dialog window to display processed image with recognized expression"""
    
    def __init__(self, parent, pil_image, expression, answer):
        super().__init__(parent)
        self.setWindowTitle("Recognition Result")
        self.setGeometry(100, 100, 900, 600)
        
        layout = QVBoxLayout()
        
        # Title with expression and answer
        title_text = f"Expression: {expression}\nAnswer: {answer}"
        title = QLabel(title_text)
        title.setFont(QFont("Courier", 11, QFont.Bold))
        title.setStyleSheet("color: darkgreen; padding: 10px; background-color: #f0f0f0;")
        layout.addWidget(title)
        
        # Display processed image
        if pil_image:
            try:
                # Convert PIL to QPixmap
                pil_image = pil_image.convert("RGB")
                data = pil_image.tobytes("raw", "RGB")
                qimage = QImage(data, pil_image.width, pil_image.height, QImage.Format_RGB888)
                pixmap = QPixmap.fromImage(qimage)
                
                # Scale to fit window
                scaled_pixmap = pixmap.scaledToWidth(850, Qt.SmoothTransformation)
                
                image_label = QLabel()
                image_label.setPixmap(scaled_pixmap)
                layout.addWidget(image_label)
            except Exception as e:
                error_label = QLabel(f"Error displaying image: {str(e)}")
                error_label.setStyleSheet("color: red;")
                layout.addWidget(error_label)
        
        self.setLayout(layout)


class ImageProcessor:
    """
    Robust preprocessing for handwritten math:
    - fractions
    - square roots
    - superscripts
    """

    @staticmethod
    def process_for_model(image_path):
        import cv2
        import numpy as np

        img = cv2.imread(image_path)
        if img is None:
            return None

        # 1️⃣ Grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 2️⃣ Strong denoising (paper texture killer)
        gray = cv2.fastNlMeansDenoising(gray, None, h=35)

        # 3️⃣ Contrast enhancement (faded ink fix)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)

        # 4️⃣ Adaptive threshold (handwriting tuned)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            35,
            12
        )

        # 5️⃣ Close gaps in radicals & fraction bars
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)

        # 6️⃣ Thicken strokes (√ and superscripts)
        kernel_dilate = np.ones((2, 2), np.uint8)
        binary = cv2.dilate(binary, kernel_dilate, iterations=1)

        # 7️⃣ Remove tiny noise components
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        cleaned = np.zeros_like(binary)

        for i in range(1, num_labels):
            x, y, w, h, area = stats[i]
            if area > 120:
                cleaned[y:y+h, x:x+w] = binary[y:y+h, x:x+w]

        # 8️⃣ Tight crop around expression
        coords = cv2.findNonZero(cleaned)
        if coords is None:
            return None

        x, y, w, h = cv2.boundingRect(coords)
        pad = 25
        cleaned = cleaned[
            max(0, y - pad):y + h + pad,
            max(0, x - pad):x + w + pad
        ]

        # 9️⃣ Normalize size (important for transformer)
        target_h = 128
        h, w = cleaned.shape
        scale = target_h / h
        resized = cv2.resize(
            cleaned,
            (int(w * scale), target_h),
            interpolation=cv2.INTER_AREA
        )

        # 🔟 White background, black ink
        final = 255 - resized

        return final




class CalculatorWidget(QWidget):
    canvasSize = (1000, 500)
    canvasPosition = (0, 0)
    toolSpace = (0, 150)
    toolStartX = canvasSize[0] + canvasPosition[0]
    toolStartY = canvasSize[1] + canvasPosition[1]
    toolMarginW = 20
    toolMarginH = 20

    exprLabelSize = (580, 80)
    exprLabelPosition = (toolMarginW, toolStartY + toolMarginH)

    ansLabelSize = (200, 80)
    ansLabelPosition = (toolMarginW + exprLabelPosition[0] + exprLabelSize[0], toolStartY + toolMarginH)

    buttonSize = (140, 80)
    buttonPosition = (toolMarginW + ansLabelPosition[0] + ansLabelSize[0], toolStartY + toolMarginH)

    uploadButtonSize = (140, 80)
    uploadButtonPosition = (toolMarginW, toolStartY + toolMarginH + buttonSize[1] + toolMarginH)

    stepwiseButtonSize = (140, 80)
    stepwiseButtonPosition = (toolMarginW + uploadButtonSize[0] + toolMarginH, toolStartY + toolMarginH + buttonSize[1] + toolMarginH)

    latexTogglePosition = (toolMarginW, toolStartY + toolMarginH + buttonSize[1] + toolMarginH + uploadButtonSize[1] + toolMarginH)

    asyncTogglePosition = (toolMarginW + 100, toolStartY + toolMarginH + buttonSize[1] + toolMarginH + uploadButtonSize[1] + toolMarginH)

    useAsync = True
    useLatex = True

    
    def __init__(self, useAsync=True, useLatex=True, model_recognizer=None):
        super().__init__()
        self.initGui(useAsync, useLatex)

        # canvas
        self.initCanvas()

        # clear button
        self.initButton()

        # upload image button
        self.initUploadButton()

        # step-wise solver button
        self.initStepwiseButton()

        # math expression label
        self.initExprLabel()

        # math evaluation label
        self.initAnsLabel()

        # use latex toggle
        self.initLatexToggle()

        # use async toggle
        self.initAsyncToggle()

        # debug
        self.initDebug()
        
        # Step-by-step evaluator
        try:
            from calculator.core.step_by_step_evaluator import StepByStepEvaluator
            self.stepwise_evaluator = StepByStepEvaluator()
        except:
            self.stepwise_evaluator = None
        
        # Image processor
        self.image_processor = ImageProcessor()
        
        # Model recognizer - FOR IMAGE UPLOAD
        self.model_recognizer = model_recognizer
        
        self.current_expression = ""
        self.current_answer = ""
        self.onDraw = None
        self.last_uploaded_image_path = None
        
        self.show()
    
    def initGui(self, useAsync, useLatex):
        self.setWindowTitle("Handwriting Calculator")
        self.setGeometry(
            100, 
            100,
            self.toolStartX + self.toolSpace[0], 
            self.toolStartY + self.toolSpace[1] + 100)
        self.useAsync = useAsync
        self.useLatex = useLatex
    
    def initCanvas(self):
        self.onDraw = None
        self.image_pos = self.canvasPosition
        self.image_size = self.canvasSize
        imw, imh = self.image_size
        self.drawing = False
        self.mouse_pos = QPoint()
        self.image = QImage(imw, imh, QImage.Format_RGB32)
        self.image.fill(Qt.white)

    def initButton(self):
        self.button = QPushButton('clear', self)
        self.button.clicked.connect(self.clear)
        self.button.resize(self.buttonSize[0], self.buttonSize[1])
        self.button.move(self.buttonPosition[0], self.buttonPosition[1])

    def initUploadButton(self):
        """Add Upload Image button"""
        self.upload_button = QPushButton('Upload\nImage', self)
        self.upload_button.clicked.connect(self.uploadImage)
        self.upload_button.resize(self.uploadButtonSize[0], self.uploadButtonSize[1])
        self.upload_button.move(self.uploadButtonPosition[0], self.uploadButtonPosition[1])

    def initStepwiseButton(self):
        """Add Step-wise Solver button"""
        self.stepwise_button = QPushButton('Step-wise', self)
        self.stepwise_button.clicked.connect(self.showStepwiseSolution)
        self.stepwise_button.resize(self.stepwiseButtonSize[0], self.stepwiseButtonSize[1])
        self.stepwise_button.move(self.stepwiseButtonPosition[0], self.stepwiseButtonPosition[1])

    def initExprLabel(self):
        # math expression label
        self.label = LatexLabel("", self)
        self.label.resize(self.exprLabelSize[0], self.exprLabelSize[1])
        self.label.move(self.exprLabelPosition[0], self.exprLabelPosition[1])
        self.label.setFont(QFont("Courier", 15))
        self.label.setStyleSheet("background: white;qproperty-alignment: AlignCenter;")
        self.label.alignment()
    
    def initAnsLabel(self):
        # math evaluation label
        self.ansLabel = LatexLabel("", self)
        self.ansLabel.resize(self.ansLabelSize[0], self.ansLabelSize[1])
        self.ansLabel.move(self.ansLabelPosition[0], self.ansLabelPosition[1])
        self.ansLabel.setFont(QFont("Courier", 15, 100))
        self.ansLabel.setStyleSheet("background: white;qproperty-alignment: AlignCenter;")
        self.idassign = 0
    
    def initLatexToggle(self):
        self.latexToggle = QCheckBox("use latex", self)
        self.latexToggle.setChecked(self.useLatex)
        self.latexToggle.stateChanged.connect(self.toggleLatex)
        self.latexToggle.move(self.latexTogglePosition[0], self.latexTogglePosition[1])

    def initAsyncToggle(self):
        self.asyncToggle = QCheckBox("use async", self)
        self.asyncToggle.setChecked(self.useAsync)
        self.asyncToggle.stateChanged.connect(self.toggleAsync)
        self.asyncToggle.move(self.asyncTogglePosition[0], self.asyncTogglePosition[1])
    
    def initDebug(self):
        self.startTime = time.time()

    def setDebugStartTime(self):
        self.startTime = time.time()

    def printDebugExecTime(self):
        elapsed = time.time() - self.startTime
        print(f"[Recognition Time] {elapsed:.3f}s")
    
    def toggleLatex(self):
        self.useLatex = not self.useLatex
        self.triggerOnDraw()
    
    def toggleAsync(self):
        self.useAsync = not self.useAsync
    
    def setExprLabel(self, txt):
        self.current_expression = txt
        
        if self.useLatex:
            self.label.setLatexText(str(txt))
        else:
            self.label.setText(str(txt))
    
    def setAnsLabel(self, txt):
        self.current_answer = txt
        
        safe_txt = str(txt)

        if safe_txt in ["True", "False"]:
            self.ansLabel.setText(safe_txt)
        else:
            self.ansLabel.setLatexText(safe_txt)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            ix, iy, iw, ih = *self.image_pos, *self.image_size
            mx, my = event.pos().x(), event.pos().y()
            if mx < ix or mx > ix + iw or my < iy or my > iy + ih:
                return
        self.drawing = True
        self.mouse_pos = event.pos()

    def mouseMoveEvent(self, event):
        if self.drawing and event.buttons() and Qt.LeftButton:
            painter = QPainter(self.image)
            painter.setPen(QPen(Qt.black, 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawLine(self.mouse_pos, event.pos())
            self.mouse_pos = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = False
        self.triggerOnDraw()

    def paintEvent(self, event):
        x, y = self.image_pos
        canvasPainter = QPainter(self) 
        canvasPainter.drawImage(x, y, self.image)
    
    def setOnDraw(self, func):
        self.onDraw = func

    def runOnDrawAsync(self, img):
        thread_pool = QThreadPool.globalInstance()
        worker = OnDrawAsyncWorker(self.onDraw, img)
        worker.signals.result.connect(self.afterOnDraw)
        thread_pool.start(worker)
    
    def triggerOnDraw(self):
        """Canvas drawing"""
        if self.onDraw:
            buffer = QBuffer()
            buffer.open(QBuffer.ReadWrite)
            self.image.save(buffer, "PNG")
            
            img_bytes = io.BytesIO(buffer.data())
            
            self.setDebugStartTime()
            
            if self.useAsync:
                self.runOnDrawAsync(img_bytes)
            else:
                try:
                    result = self.onDraw(img_bytes)
                    self.afterOnDraw(result)
                except Exception as e:
                    print(f"[Error in onDraw] {str(e)}")
                    self.setExprLabel("Error")
                    self.setAnsLabel("Error")
    
    def afterOnDraw(self, result):
        """Process recognition results from canvas"""
        self.printDebugExecTime()
        
        if not result or len(result) < 2:
            print("[Error] Invalid result from recognition")
            self.setExprLabel("?")
            self.setAnsLabel("?")
            return
        
        expr, ans = result[0], result[1]

        import sympy as sp
        from calculator.utils.expression_utils import insert_implicit_multiplication, fix_variable_x

        expr = str(expr)

# Apply cleanup
        expr = fix_variable_x(expr)
        expr = insert_implicit_multiplication(expr)

        print("DEBUG FIXED EXPR:", expr)

# Solve equation if present
        # Solve equation if present
        if "=" in expr:
            try:
                left, right = expr.split("=")

                x = sp.Symbol('x')

        # Convert equation to polynomial form
                equation_expr = sp.sympify(left) - sp.sympify(right)

        # Use polynomial solver (more stable)
                poly = sp.Poly(equation_expr, x)
                roots = poly.all_roots()

                ans = str(roots)

            except Exception as e:
                print("SYMPY ERROR:", e)
                ans = "Error"
        
        expr = str(expr) if expr else ""
        ans = str(ans) if ans else ""
        expr = final_expression_cleanup(expr)
        
        print(f"[Recognition] Expression: {expr}")
        print(f"[Recognition] Answer: {ans}")
        
        if expr and expr != "":
            try:
                expr_latex = latex(sympify(expr, evaluate=False)) if self.useLatex else expr
            except:
                expr_latex = expr
        else:
            expr_latex = expr
        
        if ans and ans != "":
            try:
                ans_latex = latex(sympify(ans, evaluate=False)) if self.useLatex else ans
            except:
                ans_latex = ans
        else:
            ans_latex = ans
        
        self.setExprLabel(expr_latex)
        self.setAnsLabel(ans_latex)
    
    def uploadImage(self):
        """Upload image and send to model recognizer"""
        file_dialog = QFileDialog()
        file_dialog.setFileMode(QFileDialog.ExistingFile)
        file_dialog.setNameFilter("Image Files (*.png *.jpg *.jpeg *.bmp *.gif)")
        
        if not file_dialog.exec_():
            return
        
        file_path = file_dialog.selectedFiles()[0]
        self.last_uploaded_image_path = file_path
        
        try:
            print("\n" + "="*70)
            print("STARTING IMAGE UPLOAD")
            print("="*70)
            
            # Step 1: Load image
            print(f"\n[Step 1] Loading image: {file_path}")
            img = cv2.imread(file_path)
            if img is None:
                self.showError("Error: Could not load image file!")
                return
            print(f"[Step 1] ✓ Image loaded: {img.shape}")
            
            # Step 2: Process image for model
            print("[Step 2] Processing image for model...")
            processed_img = self.image_processor.process_for_model(file_path)
            if processed_img is None:
                self.showError("Failed to process image")
                return
            print("[Step 2] ✓ Image processed successfully")
            
            # Step 3: Send to model recognizer
            print("[Step 3] Sending to model for recognition...")
            self.setDebugStartTime()
            
            if self.model_recognizer is None:
                self.showError("Model recognizer not initialized!\nPlease pass model_recognizer to GUICalculatorApplication()")
                return
            
            # Convert to PIL for model
            pil_img = Image.fromarray(processed_img).convert("RGB")
            
            # Call model recognizer
            recognized_expr = self.model_recognizer(pil_img)
            
            if not recognized_expr:
                self.showError("Math recognition failed - model returned no result")
                return
            
            print(f"[Step 3] ✓ Model recognition: {recognized_expr}")
            
            # Cleanup expression
            expr = cleanup_expression(str(recognized_expr))
            expr = final_expression_cleanup(expr)
            print(f"[Step 3] ✓ Cleaned expression: {expr}")
            
            # Step 4: Evaluate expression
            print("[Step 4] Evaluating expression...")
            
            try:
                from calculator.core.evaluator import Evaluator
                expr_result, ans_result = Evaluator.evaluate(expr)
                print(f"[Step 4] ✓ Expression: {expr_result}")
                print(f"[Step 4] ✓ Answer: {ans_result}")
                
                self.setExprLabel(expr_result)
                self.setAnsLabel(ans_result)
                
                # Step 5: Show results window
                print("[Step 5] Displaying results window...")
                
                try:
                    processed_pil = Image.fromarray(processed_img).convert("RGB")
                except:
                    try:
                        processed_pil = Image.open(file_path).convert("RGB")
                    except:
                        processed_pil = None
                
                process_window = ProcessedImageWindow(
                    self,
                    processed_pil,
                    str(expr_result),
                    str(ans_result)
                )
                process_window.exec_()
                print("[Step 5] ✓ Results displayed")
            
            except Exception as e:
                print(f"[Error in evaluation] {str(e)}")
                self.showError(f"Error solving expression:\n{str(e)}")
            
            print("="*70)
            print("IMAGE UPLOAD COMPLETED")
            print("="*70 + "\n")
        
        except Exception as e:
            print(f"\n✗ ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            self.showError(f"Error processing image:\n\n{str(e)}")
    
    def showError(self, message):
        """Show error dialog"""
        error_dialog = QDialog(self)
        error_dialog.setWindowTitle("Error")
        error_layout = QVBoxLayout()
        error_layout.addWidget(QLabel(message))
        error_dialog.setLayout(error_layout)
        error_dialog.exec_()
    
    def showStepwiseSolution(self):
        """Show step-wise solution"""
        if not self.stepwise_evaluator:
            self.showError("Step-wise solver not available!")
            return
        
        if not self.current_expression or self.current_expression == "":
            self.showError("Please draw or upload an expression first!")
            return
        
        try:
            result = self.stepwise_evaluator.evaluate_stepwise(self.current_expression)
            solution_window = StepWiseSolverWindow(self, self.current_expression, result)
            solution_window.exec_()
        except Exception as e:
            self.showError(f"Error in step-wise solver:\n\n{str(e)}")
    
    def clear(self):
        """Clear canvas and labels"""
        self.image.fill(Qt.white)
        self.current_expression = ""
        self.current_answer = ""
        self.last_uploaded_image_path = None
        if self.useLatex:
            self.label.setLatexText("")
            self.ansLabel.setLatexText("")
        else:
            self.label.setText("")
            self.ansLabel.setText("")
        self.update()


class GUICalculatorApplication(QApplication):
    def __init__(self, useAsync=True, useLatex=True, model_recognizer=None):
        self.app = QApplication(sys.argv)
        self.window = CalculatorWidget(useAsync, useLatex, model_recognizer)
    
    def connect(self, method):
        """Connect canvas recognizer function"""
        self.window.setOnDraw(method)
    
    def set_model_recognizer(self, recognizer):
        """Set the model recognizer for image upload"""
        self.window.model_recognizer = recognizer
    
    def run(self):
        self.app.exec_()
        self.window.show()


if __name__ == "__main__":
    calculator = GUICalculatorApplication()
    calculator.run()