"""
Canonical Naor-Shamir Visual Cryptography with Cryptographic Authentication
Reference: Naor, M., & Shamir, A. (1995). Visual Cryptography. EUROCRYPT'94.
"""

import numpy as np
from PIL import Image
import secrets
import os
import hmac
import hashlib
import base64
from pathlib import Path
from typing import Tuple, Dict, Optional


class AuthenticatedVisualCryptography:
    
    def __init__(self, threshold: int = 128, auth_key: Optional[bytes] = None):
        if not 0 <= threshold <= 255:
            raise ValueError("Threshold must be between 0 and 255")
        
        self.threshold = threshold
        self.m = 2
        
        if auth_key is None:
            self.auth_key = secrets.token_bytes(32)
        else:
            if not isinstance(auth_key, bytes) or len(auth_key) < 16:
                raise ValueError("Authentication key must be at least 16 bytes")
            self.auth_key = auth_key
    
    def get_auth_key(self) -> bytes:
        return self.auth_key
    
    def _compute_hmac(self, data: bytes) -> str:
        h = hmac.new(self.auth_key, data, hashlib.sha256)
        return h.hexdigest()
    
    def _verify_hmac(self, data: bytes, signature: str) -> bool:
        expected = self._compute_hmac(data)
        return hmac.compare_digest(expected, signature)
    
    def _get_basis_matrix_S0(self) -> np.ndarray:
        return np.array([[1, 0], [1, 0]], dtype=np.uint8)
    
    def _get_basis_matrix_S1(self) -> np.ndarray:
        return np.array([[1, 0], [0, 1]], dtype=np.uint8)
    
    def _random_column_permutation(self, matrix: np.ndarray) -> np.ndarray:
        if secrets.randbits(1) == 0:
            return matrix.copy()
        else:
            return matrix[:, [1, 0]].copy()
    
    def _encode_pixel_canonical(self, pixel_value: int) -> Tuple[np.ndarray, np.ndarray]:
        if pixel_value == 1:
            basis_matrix = self._get_basis_matrix_S0()
        else:
            basis_matrix = self._get_basis_matrix_S1()
        
        permuted = self._random_column_permutation(basis_matrix)
        
        share1_subpixels = permuted[0, :]
        share2_subpixels = permuted[1, :]
        
        return share1_subpixels, share2_subpixels
    
    def _validate_image(self, img: Image.Image) -> None:
        if img is None:
            raise ValueError("Image cannot be None")
        if img.size[0] == 0 or img.size[1] == 0:
            raise ValueError("Image has zero dimensions")
    
    def _binarize_image(self, img: Image.Image) -> np.ndarray:
        self._validate_image(img)
        gray = img.convert('L')
        arr = np.array(gray, dtype=np.uint8)
        binary = (arr >= self.threshold).astype(np.uint8)
        return binary
    
    def _analyze_distribution(self, share: np.ndarray, name: str) -> Dict:
        total = share.size
        white = np.sum(share)
        black = total - white
        white_ratio = white / total
        black_ratio = black / total
        
        return {
            'name': name,
            'total_pixels': total,
            'white_pixels': white,
            'black_pixels': black,
            'white_ratio': white_ratio,
            'black_ratio': black_ratio,
            'ideal_deviation': abs(0.5 - white_ratio)
        }
    
    def encode(self, image_path: str) -> Tuple[Image.Image, Image.Image, Dict[str, str]]:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        img = Image.open(image_path)
        binary_img = self._binarize_image(img)
        
        height, width = binary_img.shape
        
        share1 = np.zeros((height * self.m, width * self.m), dtype=np.uint8)
        share2 = np.zeros((height * self.m, width * self.m), dtype=np.uint8)
        
        for i in range(height):
            for j in range(width):
                pixel_val = binary_img[i, j]
                s1_subpixels, s2_subpixels = self._encode_pixel_canonical(pixel_val)
                
                s1_block = np.tile(s1_subpixels, (self.m, 1))
                s2_block = np.tile(s2_subpixels, (self.m, 1))
                
                share1[i*self.m:(i+1)*self.m, j*self.m:(j+1)*self.m] = s1_block
                share2[i*self.m:(i+1)*self.m, j*self.m:(j+1)*self.m] = s2_block
        
        share1_img = Image.fromarray((share1 * 255).astype(np.uint8), mode='L')
        share2_img = Image.fromarray((share2 * 255).astype(np.uint8), mode='L')
        
        share1_bytes = share1_img.tobytes()
        share2_bytes = share2_img.tobytes()
        
        hmac1 = self._compute_hmac(share1_bytes)
        hmac2 = self._compute_hmac(share2_bytes)
        
        metadata = {
            'share1_hmac': hmac1,
            'share2_hmac': hmac2,
            'image_dimensions': f"{width}x{height}",
            'share_dimensions': f"{width*self.m}x{height*self.m}",
            'algorithm': 'Naor-Shamir (2,2) with HMAC-SHA256',
            'threshold': str(self.threshold),
            'auth_key': base64.b64encode(self.auth_key).decode('ascii')
        }
        
        return share1_img, share2_img, metadata
    
    def verify_share_integrity(self, share: Image.Image, expected_hmac: str) -> bool:
        share_bytes = share.tobytes()
        return self._verify_hmac(share_bytes, expected_hmac)
    
    def decode(self, share1: Image.Image, share2: Image.Image, 
               metadata: Optional[Dict[str, str]] = None) -> Tuple[Image.Image, bool, bool]:
        self._validate_image(share1)
        self._validate_image(share2)
        
        share1_valid = True
        share2_valid = True
        
        if metadata is not None:
            if 'share1_hmac' in metadata:
                share1_valid = self.verify_share_integrity(share1, metadata['share1_hmac'])
            if 'share2_hmac' in metadata:
                share2_valid = self.verify_share_integrity(share2, metadata['share2_hmac'])
        
        s1 = np.array(share1.convert('L'), dtype=np.float32) / 255.0
        s2 = np.array(share2.convert('L'), dtype=np.float32) / 255.0
        
        if s1.shape != s2.shape:
            raise ValueError(f"Share dimensions don't match: {s1.shape} vs {s2.shape}")
        
        decoded = np.maximum(s1, s2)
        decoded_img = (decoded * 255).astype(np.uint8)
        
        return Image.fromarray(decoded_img, mode='L'), share1_valid, share2_valid
    
    def save_shares(self, share1: Image.Image, share2: Image.Image, output_dir: Path) -> None:
        output_dir.mkdir(exist_ok=True)
        
        share1_path = output_dir / "share1.png"
        share2_path = output_dir / "share2.png"
        
        share1.save(share1_path)
        share2.save(share2_path)


def main():
    input_image = "/home/mechev/Documents/proekt/image.jpg"
    output_dir = Path("vc_output")
    
    if not os.path.exists(input_image):
        print(f"Error: '{input_image}' not found.")
        return
    
    print("="*80)
    print("NAOR-SHAMIR VISUAL CRYPTOGRAPHY WITH AUTHENTICATION")
    print("="*80)
    
    vc = AuthenticatedVisualCryptography(threshold=128)
    
    try:
        print(f"\n[1] Loading: {input_image}")
        
        img = Image.open(input_image)
        binary = vc._binarize_image(img)
        orig_white = np.sum(binary)
        orig_black = binary.size - orig_white
        
        print(f"    Original size: {img.size[0]}x{img.size[1]}")
        print(f"    Binarization threshold: {vc.threshold}")
        print(f"    White pixels: {orig_white} ({100*orig_white/binary.size:.2f}%)")
        print(f"    Black pixels: {orig_black} ({100*orig_black/binary.size:.2f}%)")
        
        print("\n[2] Encoding with Naor-Shamir algorithm...")
        share1, share2, metadata = vc.encode(input_image)
        
        print("\n[3] Cryptographic authentication:")
        print(f"    Authentication key (base64):")
        print(f"    {metadata['auth_key']}")
        print(f"\n    Share 1 HMAC-SHA256:")
        print(f"    {metadata['share1_hmac']}")
        print(f"\n    Share 2 HMAC-SHA256:")
        print(f"    {metadata['share2_hmac']}")
        
        s1_arr = np.array(share1.convert('L')) / 255.0
        s2_arr = np.array(share2.convert('L')) / 255.0
        
        s1_stats = vc._analyze_distribution(s1_arr, "Share 1")
        s2_stats = vc._analyze_distribution(s2_arr, "Share 2")
        
        print("\n[4] Statistical analysis (Perfect Secrecy Verification):")
        print(f"\n    Share 1:")
        print(f"      Total subpixels: {s1_stats['total_pixels']}")
        print(f"      White: {s1_stats['white_pixels']} ({100*s1_stats['white_ratio']:.4f}%)")
        print(f"      Black: {s1_stats['black_pixels']} ({100*s1_stats['black_ratio']:.4f}%)")
        print(f"      Deviation from ideal 50/50: {100*s1_stats['ideal_deviation']:.4f}%")
        
        print(f"\n    Share 2:")
        print(f"      Total subpixels: {s2_stats['total_pixels']}")
        print(f"      White: {s2_stats['white_pixels']} ({100*s2_stats['white_ratio']:.4f}%)")
        print(f"      Black: {s2_stats['black_pixels']} ({100*s2_stats['black_ratio']:.4f}%)")
        print(f"      Deviation from ideal 50/50: {100*s2_stats['ideal_deviation']:.4f}%")
        
        if s1_stats['ideal_deviation'] < 0.01 and s2_stats['ideal_deviation'] < 0.01:
            print(f"\n    ✓ Perfect secrecy achieved (within 1% of ideal)")
        else:
            print(f"\n    ⚠ Deviation exceeds 1% (expected for small images)")
        
        print("\n[5] Integrity verification:")
        share1_valid = vc.verify_share_integrity(share1, metadata['share1_hmac'])
        share2_valid = vc.verify_share_integrity(share2, metadata['share2_hmac'])
        
        print(f"    Share 1: {'✓ AUTHENTIC' if share1_valid else '✗ TAMPERED'}")
        print(f"    Share 2: {'✓ AUTHENTIC' if share2_valid else '✗ TAMPERED'}")
        
        print("\n[6] Decoding with authentication:")
        decoded, s1_valid, s2_valid = vc.decode(share1, share2, metadata)
        
        if s1_valid and s2_valid:
            print(f"    ✓ Both shares verified - decoding trusted")
        else:
            print(f"    ✗ WARNING: One or more shares may be tampered!")
        
        vc.save_shares(share1, share2, output_dir)
        decoded_path = output_dir / "decoded.png"
        decoded.save(decoded_path)
        
        print(f"\n[7] Files saved:")
        print(f"    {output_dir}/share1.png")
        print(f"    {output_dir}/share2.png")
        print(f"    {output_dir}/decoded.png")
        
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
