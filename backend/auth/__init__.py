"""
Authentication package
Simple JWT-based authentication for user identification
"""
from .dependencies import get_current_user
from .password import verify_password, hash_password

__all__ = ["get_current_user", "verify_password", "hash_password"]
