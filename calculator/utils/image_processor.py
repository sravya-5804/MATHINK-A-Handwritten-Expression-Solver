"""
Aggressive Image Cleaner
Converts messy images to CLEAN format like your sample
File: calculator/utils/image_processor.py
"""

import cv2
import numpy as np
from PIL import Image
import io

class ImageQualityChecker:
    """Check if image is already clean"""
    
    def is_image_clean(self, image_path):
        """Check image quality"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return False
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            std_brightness = np.std(gray)
            
            # Clean image: very bright, uniform
            is_bright = mean_brightness > 230
            is_uniform = std_brightness < 15
            is_clean = is_bright and is_uniform
            
            print(f"\n--- Quality Check ---")
            print(f"Brightness: {mean_brightness:.0f} (clean if > 230)")
            print(f"Uniformity: {std_brightness:.0f} (clean if < 15)")
            print(f"Status: {'CLEAN' if is_clean else 'NEEDS CLEANING'}\n")
            
            return is_clean
        except:
            return False


class AggressiveImageCleaner:
    """
    Aggressive cleaning to make messy images CLEAN
    """
    
    def __init__(self):
        pass
    
    def clean_image(self, image_path_or_bytes):
        """
        Aggressive cleaning: convert messy → clean
        """
        try:
            print("\n" + "="*60)
            print("AGGRESSIVE IMAGE CLEANING")
            print("Converting to clean format...")
            print("="*60)
            
            # Read image
            if isinstance(image_path_or_bytes, str):
                img = cv2.imread(image_path_or_bytes)
            else:
                nparr = np.frombuffer(image_path_or_bytes.read(), np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if img is None:
                return None
            
            print(f"✓ Image loaded: {img.shape}")
            
            # STEP 1: Convert to grayscale
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            print("✓ Converted to grayscale")
            
            # STEP 2: Aggressive denoising
            denoised = cv2.fastNlMeansDenoising(gray, None, 15, 10, 21)
            print("✓ Denoised image")
            
            # STEP 3: Apply bilateral filter (preserve edges, remove gradients)
            bilateral = cv2.bilateralFilter(denoised, 9, 75, 75)
            print("✓ Applied bilateral filter")
            
            # STEP 4: CLAHE for contrast
            clahe = cv2.createCLAHE(clipLimit=5.0, tileGridSize=(8, 8))
            enhanced = clahe.apply(bilateral)
            print("✓ Enhanced contrast")
            
            # STEP 5: Aggressive threshold
            _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            print("✓ Applied threshold")
            
            # STEP 6: Ensure white background
            if np.mean(binary) < 127:
                binary = cv2.bitwise_not(binary)
            print("✓ Ensured white background")
            
            # STEP 7: Aggressive morphological cleanup
            kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            
            # Remove small noise
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=2)
            print("✓ Removed small noise")
            
            # Fill small holes
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large, iterations=2)
            print("✓ Filled holes")
            
            # STEP 8: Make colors PURE
            binary = np.where(binary > 127, 255, 0).astype(np.uint8)
            print("✓ Pure black and white")
            
            # STEP 9: Remove border artifacts
            h, w = binary.shape
            binary[0:10, :] = 255
            binary[h-10:h, :] = 255
            binary[:, 0:10] = 255
            binary[:, w-10:w] = 255
            print("✓ Removed borders")
            
            # STEP 10: Dilate slightly to recover thin strokes
            kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            binary = cv2.dilate(binary, kernel_dilate, iterations=1)
            print("✓ Recovered strokes")
            
            print("="*60)
            print("✓ CLEANING COMPLETE!")
            print("  - Image now in CLEAN format")
            print("="*60 + "\n")
            
            return binary
        
        except Exception as e:
            print(f"ERROR: {str(e)}")
            import traceback
            traceback.print_exc()
            return None


class ImageConverter:
    """Main converter"""
    
    def __init__(self):
        self.cleaner = AggressiveImageCleaner()
        self.quality_checker = ImageQualityChecker()
    
    def convert_handwritten_to_clean(self, image_path_or_bytes):
        """Clean messy image"""
        return self.cleaner.clean_image(image_path_or_bytes)
    
    def automatic_pipeline(self, image_path):
        """Auto pipeline"""
        is_clean = self.quality_checker.is_image_clean(image_path)
        
        if is_clean:
            print("→ Image already CLEAN")
            print("→ Using as-is\n")
            img = cv2.imread(image_path)
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            print("→ Image is MESSY")
            print("→ Cleaning aggressively...\n")
            return self.cleaner.clean_image(image_path)
    
    def save_result(self, image, output_path):
        """Save"""
        try:
            if isinstance(image, np.ndarray):
                cv2.imwrite(output_path, image)
            elif isinstance(image, Image.Image):
                image.save(output_path)
            return True
        except:
            return False


print("""
╔════════════════════════════════════════════════════════════╗
║     Aggressive Image Cleaner Loaded                        ║
║                                                            ║
║  Converts MESSY images to CLEAN format                    ║
║  Like your working sample image!                          ║
║                                                            ║
╚════════════════════════════════════════════════════════════╝
""")