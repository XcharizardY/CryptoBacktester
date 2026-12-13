"""Deprecated entry point for the CryptoBacktester.

The implementation now lives in the ``crypto_backtester`` package. Prefer:

    python -m crypto_backtester --help

or the installed ``crypto-backtester`` command. This shim keeps the old
command working for existing users.
"""

from crypto_backtester.cli import main

if __name__ == "__main__":
    main()
