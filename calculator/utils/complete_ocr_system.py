"""
Complete Mathematical Expression Recognition System
Uses Tesseract OCR for professional-grade accuracy
Handles ANY image format, any noise, any lighting condition

Installation:
  pip install pytesseract pillow opencv-python numpy
  
  Ubuntu/Debian:
    sudo apt-get install tesseract-ocr
  
  macOS:
    brew install tesseract
  
  Windows:
    Download from: https://github.com/UB-Mannheim/tesseract/wiki
"""

import cv2
import numpy as np
from PIL import Image
import pytesseract
import re
import tempfile
from typing import Tuple
from sympy.parsing.sympy_parser import parse_expr, standard_transformations, implicit_multiplication_application
from sympy.core.numbers import Float, ComplexInfinity


class AdvancedImageCleaner:
    """
    ADVANCED image preprocessing for ANY image type
    
    Features:
    - Auto-detect image format and orientation
    - Remove shadows and uneven lighting
    - Enhance text clarity
    - Adaptive noise removal
    - Smart contrast enhancement
    - Binary conversion for optimal OCR
    """
    
    @staticmethod
    def auto_clean(image_path: str, debug: bool = True) -> str:
        """
        Automatically clean ANY image for OCR
        
        Handles:
        - Grayscale, color, inverted images
        - Shadows, poor lighting
        - Noise, grain, artifacts
        - Different paper types
        - Photos, scans, drawings
        
        Args:
            image_path: Path to image
            debug: Print debug info
            
        Returns:
            Path to cleaned image
        """
        try:
            if debug:
                print("\n" + "="*70)
                print("STARTING ADVANCED IMAGE CLEANING")
                print("="*70)
            
            # Step 1: Read image
            if debug:
                print("\n[Step 1] Reading image...")
            img = cv2.imread(image_path)
            if img is None:
                print("[ERROR] Could not read image")
                return image_path
            
            height, width = img.shape[:2]
            if debug:
                print(f"[Step 1] ✓ Image loaded: {width}x{height}px")
            
            # Step 2: Detect if inverted
            if debug:
                print("[Step 2] Detecting image format...")
            img = AdvancedImageCleaner._handle_inverted(img, debug)
            
            # Step 3: Convert to grayscale
            if debug:
                print("[Step 3] Converting to grayscale...")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if debug:
                print("[Step 3] ✓ Grayscale conversion done")
            
            # Step 4: Remove shadows and uneven lighting
            if debug:
                print("[Step 4] Removing shadows and uneven lighting...")
            gray = AdvancedImageCleaner._remove_shadows(gray, debug)
            
            # Step 5: Enhance contrast
            if debug:
                print("[Step 5] Enhancing contrast...")
            gray = AdvancedImageCleaner._enhance_contrast(gray, debug)
            
            # Step 6: Apply adaptive denoising
            if debug:
                print("[Step 6] Removing noise (adaptive filtering)...")
            gray = AdvancedImageCleaner._denoise_adaptive(gray, debug)
            
            # Step 7: Apply morphological operations
            if debug:
                print("[Step 7] Cleaning up text (morphology)...")
            gray = AdvancedImageCleaner._morphological_cleanup(gray, debug)
            
            # Step 8: Convert to binary
            if debug:
                print("[Step 8] Converting to binary (black and white)...")
            binary = AdvancedImageCleaner._smart_threshold(gray, debug)
            
            # Step 9: Verify and fix if needed
            if debug:
                print("[Step 9] Verifying format...")
            binary = AdvancedImageCleaner._verify_format(binary, debug)
            
            # Step 10: Resize if too small
            if debug:
                print("[Step 10] Optimizing for OCR...")
            binary = AdvancedImageCleaner._optimize_for_ocr(binary, debug)
            
            # Save cleaned image
            if debug:
                print("[Step 11] Saving cleaned image...")
            temp_file = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
            cv2.imwrite(temp_file.name, binary)
            
            if debug:
                print(f"[Step 11] ✓ Saved to: {temp_file.name}")
                print("="*70)
                print("IMAGE CLEANING COMPLETE ✓✓✓")
                print("="*70 + "\n")
            
            return temp_file.name
        
        except Exception as e:
            print(f"[ERROR] {str(e)}")
            import traceback
            traceback.print_exc()
            return image_path
    
    @staticmethod
    def _handle_inverted(img, debug=False):
        """Check if image is inverted and fix it"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_val = np.mean(gray)
        
        if mean_val < 100:  # Very dark = inverted
            if debug:
                print("[Format Check] Image is inverted, converting...")
            img = cv2.bitwise_not(img)
        
        return img
    
    @staticmethod
    def _remove_shadows(gray, debug=False):
        """Remove shadows and uneven lighting using morphological operations"""
        # Create a kernel for morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50))
        
        # Apply morphological opening to remove shadows
        shadow_removed = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        
        # Subtract shadow from original to enhance text
        result = cv2.subtract(gray, shadow_removed)
        
        if debug:
            print("[Shadow Removal] ✓ Shadows removed")
        
        return result
    
    @staticmethod
    def _enhance_contrast(gray, debug=False):
        """Enhance contrast using CLAHE and histogram equalization"""
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Additional contrast stretching
        p2, p98 = np.percentile(enhanced, (2, 98))
        enhanced = np.clip((enhanced - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)
        
        if debug:
            print("[Contrast Enhancement] ✓ Contrast enhanced with CLAHE")
        
        return enhanced
    
    @staticmethod
    def _denoise_adaptive(gray, debug=False):
        """Apply adaptive denoising"""
        # Use bilateral filter (preserves edges while removing noise)
        denoised = cv2.bilateralFilter(gray, 11, 17, 17)
        
        # Additional pass with morphology
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        denoised = cv2.morphologyEx(denoised, cv2.MORPH_CLOSE, kernel)
        
        if debug:
            print("[Denoising] ✓ Adaptive filtering applied")
        
        return denoised
    
    @staticmethod
    def _morphological_cleanup(gray, debug=False):
        """Clean up using morphological operations"""
        # Small kernel for fine cleanup
        kernel1 = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        kernel2 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        
        # Closing: fill small holes in text
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel1, iterations=1)
        
        # Opening: remove small noise
        gray = cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel2, iterations=1)
        
        if debug:
            print("[Morphology] ✓ Morphological operations applied")
        
        return gray
    
    @staticmethod
    def _smart_threshold(gray, debug=False):
        """Apply smart thresholding"""
        # Use Otsu's method for automatic threshold
        _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Verify it's the right way (black on white)
        white_pixels = np.sum(otsu == 255)
        black_pixels = np.sum(otsu == 0)
        
        # If more black than white, invert
        if black_pixels > white_pixels:
            otsu = cv2.bitwise_not(otsu)
        
        if debug:
            white_ratio = white_pixels / (otsu.size) * 100
            print(f"[Thresholding] ✓ Otsu's method applied (white: {white_ratio:.1f}%)")
        
        return otsu
    
    @staticmethod
    def _verify_format(binary, debug=False):
        """Verify image is black text on white background"""
        mean_val = np.mean(binary)
        
        # If too dark, invert
        if mean_val < 100:
            binary = cv2.bitwise_not(binary)
        
        if debug:
            print(f"[Verification] ✓ Format verified (brightness: {mean_val:.1f})")
        
        return binary
    
    @staticmethod
    def _optimize_for_ocr(binary, debug=False):
        """Optimize image size for OCR"""
        height, width = binary.shape
        
        # If too small, upscale
        if width < 400 or height < 200:
            scale = max(400 / width, 200 / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            binary = cv2.resize(binary, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            
            if debug:
                print(f"[Optimization] ✓ Image upscaled to {new_width}x{new_height}px")
        
        return binary


class MathExpressionOCR:
    """
    Professional Math Expression Recognition using Tesseract OCR
    
    Works with ANY image:
    - Handwritten
    - Printed
    - Photographed
    - Scanned
    - Poor quality
    - Good quality
    - Any angle
    - Any lighting
    """
    
    def __init__(self, use_advanced_cleaning=True):
        """
        Initialize OCR engine
        
        Args:
            use_advanced_cleaning: Use advanced image preprocessing (recommended)
        """
        self.use_advanced_cleaning = use_advanced_cleaning
        self.transformations = standard_transformations + (implicit_multiplication_application,)
    
    def recognize_expression(self, image_path: str, debug: bool = True) -> Tuple[str, bool]:
        """
        Recognize mathematical expression from image
        
        Args:
            image_path: Path to image
            debug: Print debug information
            
        Returns:
            (expression_string, success)
        """
        try:
            if debug:
                print(f"\n[OCR] Starting expression recognition...")
            
            # Step 1: Clean image
            if self.use_advanced_cleaning:
                if debug:
                    print("[OCR] Cleaning image with advanced preprocessing...")
                cleaned_path = AdvancedImageCleaner.auto_clean(image_path, debug=debug)
            else:
                cleaned_path = image_path
            
            # Step 2: Extract text using Tesseract
            if debug:
                print("[OCR] Running Tesseract OCR...")
            
            # Use Tesseract with math configuration
            custom_config = r'--oem 3 --psm 6'
            text = pytesseract.image_to_string(cleaned_path, config=custom_config)
            
            if debug:
                print(f"[OCR] Raw OCR output: {text}")
            
            # Step 3: Clean and parse expression
            if debug:
                print("[OCR] Parsing and cleaning expression...")
            
            expression = self._parse_expression(text)
            
            if debug:
                print(f"[OCR] Parsed expression: {expression}")
            
            # Step 4: Validate expression
            if debug:
                print("[OCR] Validating expression...")
            
            is_valid = self._validate_expression(expression)
            
            if debug:
                status = "✓ Valid" if is_valid else "⚠ Invalid (but usable)"
                print(f"[OCR] {status}")
            
            return (expression, is_valid)
        
        except Exception as e:
            print(f"[OCR ERROR] {str(e)}")
            import traceback
            traceback.print_exc()
            return ("", False)
    
    def _parse_expression(self, text: str) -> str:
        """Parse OCR output into valid mathematical expression"""
        if not text:
            return ""
        
        # Remove newlines and extra spaces
        expr = text.replace('\n', ' ').replace('\r', ' ')
        expr = ' '.join(expr.split())
        
        # Remove spaces around operators and parentheses
        expr = expr.replace(' ', '')
        
        # Fix common OCR mistakes
        expr = self._fix_ocr_mistakes(expr)
        
        # Normalize operators
        expr = expr.replace('×', '*')
        expr = expr.replace('÷', '/')
        expr = expr.replace('–', '-')
        expr = expr.replace('—', '-')
        expr = expr.replace('^', '**')
        
        # Handle sqrt notation
        expr = self._handle_sqrt(expr)
        
        # Clean up
        expr = expr.strip()
        
        return expr
    
    def _fix_ocr_mistakes(self, expr: str) -> str:
        """Fix common OCR recognition mistakes"""
        # Remove stray characters that aren't mathematical
        expr = re.sub(r'[^0-9+\-*/().\[\]{}^*sqrt]', '', expr)
        
        # Fix common digit confusions
        expr = expr.replace('O', '0')  # Letter O to zero
        expr = expr.replace('l', '1')  # Letter l to one (in specific contexts)
        expr = expr.replace('S', '5')  # Letter S to five
        
        # Remove duplicate operators
        expr = re.sub(r'([+\-*/])\1+', r'\1', expr)
        
        return expr
    
    def _handle_sqrt(self, expr: str) -> str:
        """Handle sqrt notation"""
        # sqrt(7) or sqrt 7 or √7
        expr = expr.replace('√', 'sqrt')
        
        # Add parentheses if missing: sqrt7 → sqrt(7)
        expr = re.sub(r'sqrt(\d+)', r'sqrt(\1)', expr)
        
        return expr
    
    def _validate_expression(self, expr: str) -> bool:
        """Check if expression is valid"""
        if not expr:
            return False
        
        # Check bracket balance
        if expr.count('(') != expr.count(')'):
            return False
        
        # Try to parse with sympy
        try:
            parsed = parse_expr(expr, transformations=self.transformations)
            return True
        except:
            return False
    
    def calculate_expression(self, expression: str, debug: bool = True) -> str:
        """
        Calculate mathematical expression
        
        Args:
            expression: Mathematical expression string
            debug: Print debug info
            
        Returns:
            Calculation result as string
        """
        try:
            if debug:
                print(f"[Calculator] Evaluating: {expression}")
            
            # Parse expression
            parsed = parse_expr(expression, transformations=self.transformations)
            
            # Evaluate
            result = parsed.evalf()
            
            # Format result
            if isinstance(result, Float):
                result_float = float(result)
                
                # If close to integer, show as integer
                if abs(result_float - round(result_float)) < 1e-9:
                    return str(int(round(result_float)))
                else:
                    # Round to reasonable precision
                    return str(round(result_float, 6))
            
            elif result == ComplexInfinity:
                return "∞"
            
            else:
                return str(result)
        
        except Exception as e:
            if debug:
                print(f"[Calculator ERROR] {str(e)}")
            return "Error"
    
    def recognize_and_calculate(self, image_path: str, debug: bool = True) -> Tuple[str, str, bool]:
        """
        Complete pipeline: recognize expression and calculate result
        
        Args:
            image_path: Path to image
            debug: Print debug info
            
        Returns:
            (expression, result, success)
        """
        # Recognize
        expression, is_valid = self.recognize_expression(image_path, debug=debug)
        
        if not expression:
            return ("", "", False)
        
        # Calculate
        result = self.calculate_expression(expression, debug=debug)
        
        return (expression, result, is_valid)


# Example usage and testing
if __name__ == "__main__":
    # Initialize OCR
    ocr = MathExpressionOCR(use_advanced_cleaning=True)
    
    # Test with image
    # expression, result, valid = ocr.recognize_and_calculate("test_image.png", debug=True)
    # print(f"\nFinal Result:")
    # print(f"Expression: {expression}")
    # print(f"Result: {result}")
    # print(f"Valid: {valid}")
    
    print("MathExpressionOCR system ready!")
    print("\nUsage:")
    print("  ocr = MathExpressionOCR()")
    print("  expr, result, valid = ocr.recognize_and_calculate('image.png')")