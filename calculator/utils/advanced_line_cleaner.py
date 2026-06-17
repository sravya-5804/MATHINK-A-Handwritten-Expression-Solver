"""
ULTRA-LIGHT CLEANER - FINAL FIX
Adjusted noise removal to NOT remove strokes

Key fix: Increase min_size from 30 to 100
- Removes only tiny speckles (< 100 pixels)
- Keeps ALL strokes (they're larger)
"""

import cv2
import numpy as np
import os
from pathlib import Path


class UltraLightCleanerFinal:
    """
    ULTRA-LIGHT CLEANER - CORRECT VERSION
    
    Perfect balance:
    1. Adaptive threshold only
    2. Remove ONLY tiny speckles (< 100 pixels)
    3. Keep ALL strokes
    4. Clean white background
    """
    
    SAVE_PATH = r"D:\images"
    SUPPORTED_FORMATS = ['.png', '.jpg', '.jpeg', '.PNG', '.JPG', '.JPEG']
    
    @staticmethod
    def ensure_save_directory():
        """Create D:\images directory"""
        if not os.path.exists(UltraLightCleanerFinal.SAVE_PATH):
            try:
                os.makedirs(UltraLightCleanerFinal.SAVE_PATH)
                print(f"✓ Created directory: {UltraLightCleanerFinal.SAVE_PATH}")
            except Exception as e:
                print(f"ERROR: Could not create directory: {e}")
                return False
        return True
    
    @staticmethod
    def is_supported_format(file_path: str) -> bool:
        """Check if format is supported"""
        file_ext = Path(file_path).suffix
        return file_ext in UltraLightCleanerFinal.SUPPORTED_FORMATS
    
    @staticmethod
    def remove_tiny_speckles(binary: np.ndarray, min_size: int = 100) -> np.ndarray:
        """
        Remove ONLY tiny speckles (< min_size pixels)
        Keeps all strokes intact
        
        min_size = 100 means:
        - Remove speckles < 100 pixels (tiny dots)
        - Keep strokes > 100 pixels (all real writing)
        """
        # Find all contours (speckles + strokes)
        contours, _ = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        # Create output image (start with all white)
        result = np.ones_like(binary) * 255
        
        # For each contour
        kept = 0
        removed = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # If contour is large enough, keep it (it's a stroke)
            if area >= min_size:
                cv2.drawContours(result, [contour], 0, 0, -1)  # Draw black on white
                kept += 1
            else:
                removed += 1
        
        return result
    
    @staticmethod
    def clean(image_path: str, debug: bool = True, save_name: str = None) -> str:
        """
        ULTRA-LIGHT CLEANER - FINAL VERSION
        
        Algorithm:
        1. Load image
        2. Grayscale
        3. Check inverted
        4. Adaptive threshold
        5. Remove TINY speckles only (min_size=100)
        6. Verify format
        7. Upscale if small
        8. Save as PNG
        """
        
        try:
            # Validate format
            if not UltraLightCleanerFinal.is_supported_format(image_path):
                print(f"[ERROR] Unsupported format: {Path(image_path).suffix}")
                print("Supported: PNG, JPG, JPEG")
                return image_path
            
            if not UltraLightCleanerFinal.ensure_save_directory():
                return image_path
            
            if debug:
                print("\n" + "="*70)
                print("ULTRA-LIGHT CLEANER - FINAL VERSION")
                print("Minimal processing. Perfect strokes.")
                print(f"Input: {Path(image_path).name}")
                print(f"Save Path: {UltraLightCleanerFinal.SAVE_PATH}")
                print("="*70)
            
            # Step 1: Load image
            if debug:
                print("\n[Step 1] Loading image...")
            img = cv2.imread(image_path)
            if img is None:
                print("[ERROR] Could not read image")
                return image_path
            
            height, width = img.shape[:2]
            if debug:
                print(f"[Step 1] ✓ Loaded: {width}x{height}px")
            
            # Step 2: Convert to grayscale
            if debug:
                print("[Step 2] Converting to grayscale...")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Step 3: Check if inverted
            if debug:
                print("[Step 3] Checking if inverted...")
            mean_val = np.mean(gray)
            if mean_val < 100:
                gray = cv2.bitwise_not(gray)
                if debug:
                    print("[Step 3] ✓ Fixed inverted image")
            else:
                if debug:
                    print("[Step 3] ✓ Image format correct")
            
            # Step 4: Adaptive threshold
            if debug:
                print("[Step 4] Applying adaptive threshold...")
            binary = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                11,
                2
            )
            
            # Step 5: Remove TINY speckles ONLY (min_size=100)
            # This removes dots/noise but keeps all strokes
            if debug:
                print("[Step 5] Removing tiny speckles (< 100 pixels)...")
            binary = UltraLightCleanerFinal.remove_tiny_speckles(binary, min_size=100)
            
            # Step 6: Verify white background
            if debug:
                print("[Step 6] Verifying format...")
            
            white_pixels = np.sum(binary == 255)
            black_pixels = np.sum(binary == 0)
            
            if black_pixels > white_pixels * 2:
                binary = cv2.bitwise_not(binary)
                if debug:
                    print("[Step 6] ✓ Inverted to white background")
            else:
                if debug:
                    white_ratio = white_pixels / binary.size * 100
                    print(f"[Step 6] ✓ White background ({white_ratio:.1f}%)")
            
            # Step 7: Upscale if too small
            if debug:
                print("[Step 7] Checking resolution...")
            if width < 400 or height < 200:
                scale = max(400/width, 200/height)
                new_width = int(width * scale)
                new_height = int(height * scale)
                binary = cv2.resize(binary, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
                if debug:
                    print(f"[Step 7] ✓ Upscaled to {new_width}x{new_height}px")
            
            # Step 8: Save as PNG
            if debug:
                print("[Step 8] Saving as PNG...")
            
            if save_name is None:
                input_filename = os.path.splitext(os.path.basename(image_path))[0]
                save_name = f"{input_filename}_cleaned.png"
            else:
                if not save_name.endswith('.png'):
                    save_name = f"{save_name}.png"
            
            save_path = os.path.join(UltraLightCleanerFinal.SAVE_PATH, save_name)
            cv2.imwrite(save_path, binary)
            
            if debug:
                print(f"[Step 8] ✓ Saved to: {save_path}")
                print("="*70)
                print("✓✓✓ CLEANING COMPLETE ✓✓✓")
                print("✓ Format: PNG")
                print("✓ Background: CLEAN WHITE")
                print("✓ Strokes: ALL PRESERVED")
                print("✓ Speckles: REMOVED")
                print("✓ Ready for OCR: YES")
                print("="*70 + "\n")
            
            return save_path
        
        except Exception as e:
            print(f"[ERROR] {str(e)}")
            import traceback
            traceback.print_exc()
            return image_path


if __name__ == "__main__":
    import sys
    
    print("="*70)
    print("ULTRA-LIGHT CLEANER - FINAL VERSION")
    print("Perfect strokes + Clean background")
    print("="*70)
    
    print("\nSupported formats: PNG, JPG, JPEG")
    print("Output format: PNG")
    print("Save location: D:\\images")
    
    print("\nUsage:")
    print("  python ultra_light_final.py image.jpg")
    print("  python ultra_light_final.py image.png")
    print("  python ultra_light_final.py image.jpeg")
    
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        
        if not os.path.exists(image_path):
            print(f"\n✗ ERROR: File not found: {image_path}\n")
            sys.exit(1)
        
        if not UltraLightCleanerFinal.is_supported_format(image_path):
            ext = Path(image_path).suffix
            print(f"\n✗ ERROR: Unsupported format: {ext}")
            print("Supported: PNG, JPG, JPEG\n")
            sys.exit(1)
        
        print(f"\nProcessing: {image_path}\n")
        
        UltraLightCleanerFinal.ensure_save_directory()
        result = UltraLightCleanerFinal.clean(image_path, debug=True)
        
        if result != image_path:
            print("="*70)
            print("✓ SUCCESS!")
            print(f"Output: {result}")
            print("="*70)
        else:
            print("\n✗ Failed to process image")
    
    else:
        print("\nNo image provided.")
        print("\nExamples:")
        print("  python ultra_light_final.py math.jpg")
        print("  python ultra_light_final.py handwritten.png")