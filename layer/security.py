# Copyright (c) 2025 The SubText Project Contributors
# SubText is licensed under Mulan PubL v2.
# You can use this software according to the terms and conditions of the Mulan PubL v2.
# You may obtain a copy of Mulan PubL v2 at:
#          http://license.coscl.org.cn/MulanPubL-2.0
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PubL v2 for more details.

import secrets
import hmac
import hashlib
from typing import Optional, Tuple, Union
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt


class SecurityLayer:
    _SALT_LEN = 4
    _TAG_LEN = 4

    _SCRYPT_N = 2 ** 18
    _SCRYPT_R = 8
    _SCRYPT_P = 1
    _SCRYPT_CONTEXT = b"subtext-hmac-v1-context"

    def __init__(self):
        pass

    def _derive_session_material(self, msg_salt: bytes, password: bytes) -> Tuple[bytes, bytes, bytes]:
        kdf = Scrypt(
            salt=self._SCRYPT_CONTEXT + msg_salt,
            length=32 + 16 + 32,
            n=self._SCRYPT_N,
            r=self._SCRYPT_R,
            p=self._SCRYPT_P,
        )
        material = kdf.derive(password)
        enc_key = material[0:32]
        iv = material[32:48]
        mac_key = material[48:80]
        return enc_key, iv, mac_key

    def process_pipeline(self, raw_data: Union[str, bytes], password: str) -> bytes:
        if not isinstance(password, str) or not password:
            raise ValueError("Invalid password: must be a non-empty string")
        if self._TAG_LEN > 32:
            raise ValueError(f"_TAG_LEN ({self._TAG_LEN}) cannot exceed SHA-256 digest size (32)")
        password = password.encode("utf-8")
        if isinstance(raw_data, str):
            plaintext = raw_data.encode("utf-8")
        else:
            plaintext = bytes(raw_data)
        if not plaintext:
            raise ValueError("Empty input cannot be processed")
        salt = secrets.token_bytes(self._SALT_LEN)
        enc_key, iv, mac_key = self._derive_session_material(salt, password)
        cipher = Cipher(algorithms.AES(enc_key), modes.CTR(iv))
        encryptor = cipher.encryptor()
        ciphertext = encryptor.update(plaintext) + encryptor.finalize()
        h = hmac.new(mac_key, salt + ciphertext, hashlib.sha256)
        tag = h.digest()[:self._TAG_LEN]
        return salt + ciphertext + tag

    def reverse_pipeline(self, payload: bytes, password: str) -> Optional[bytes]:
        if not isinstance(password, str) or not password:
            raise ValueError("Invalid password: must be a non-empty string")
        if self._TAG_LEN > 32:
            raise ValueError(f"_TAG_LEN ({self._TAG_LEN}) cannot exceed SHA-256 digest size (32)")
        password = password.encode("utf-8")
        if payload is None:
            return None
        min_len = self._SALT_LEN + self._TAG_LEN
        if len(payload) <= min_len:
            return None
        salt = payload[:self._SALT_LEN]
        tag_received = payload[-self._TAG_LEN:]
        ciphertext = payload[self._SALT_LEN : -self._TAG_LEN]
        try:
            enc_key, iv, mac_key = self._derive_session_material(salt, password)
            h = hmac.new(mac_key, salt + ciphertext, hashlib.sha256)
            tag_calculated = h.digest()[:self._TAG_LEN]
            if not hmac.compare_digest(tag_received, tag_calculated):
                return None
            cipher = Cipher(algorithms.AES(enc_key), modes.CTR(iv))
            decryptor = cipher.decryptor()
            plaintext = decryptor.update(ciphertext) + decryptor.finalize()
            return plaintext
        except Exception:
            return None


# --- 测试用例 ---
if __name__ == "__main__":
    pwd = "my-super-secret-password"
    msg = b"Hello, World! This is a secret message."

    layer = SecurityLayer()

    # 测试 1: 加密解密完整性
    print("Test 1: Encrypt/Decrypt Consistency")
    bits = layer.process_pipeline(msg, pwd)
    print(f"Cipher Bits (First 50): {bits[:50]}...")
    decrypted = layer.reverse_pipeline(bits, pwd)
    assert decrypted == msg
    print("-> Success!\n")

    # 测试 2: 相同明文，相同密码，密文必须不同 (Indeterminism)
    print("Test 2: Indeterminism Check")
    bits1 = layer.process_pipeline(msg, pwd)
    bits2 = layer.process_pipeline(msg, pwd)
    print(f"Run 1: {bits1[:20]}...")
    print(f"Run 2: {bits2[:20]}...")
    assert bits1 != bits2
    # 确保不同密文都能解密回原明文
    assert layer.reverse_pipeline(bits1, pwd) == msg
    assert layer.reverse_pipeline(bits2, pwd) == msg
    print("-> Success! Ciphertexts are unique per session.\n")
