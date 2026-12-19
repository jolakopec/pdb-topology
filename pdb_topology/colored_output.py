"""Colored console output for domain detection results."""

import sys


class Colors:
    """ANSI color codes."""
    RESET = '\033[0m'
    BOLD = '\033[1m'
    DIM = '\033[2m'

    # Foreground colors
    RED = '\033[91m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    WHITE = '\033[97m'

    # Background colors
    BG_RED = '\033[101m'
    BG_GREEN = '\033[102m'
    BG_YELLOW = '\033[103m'

    # Special
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'


def print_warning(message: str) -> None:
    """Print warning in yellow.

    Args:
        message: Warning message
    """
    sys.stderr.write(f"{Colors.YELLOW}Warning: {message}{Colors.RESET}\n")


def print_error(message: str) -> None:
    """Print error in red.

    Args:
        message: Error message
    """
    sys.stderr.write(f"{Colors.RED}Error: {message}{Colors.RESET}\n")


def print_success(message: str) -> None:
    """Print success message in green.

    Args:
        message: Success message
    """
    sys.stderr.write(f"{Colors.GREEN}✓ {message}{Colors.RESET}\n")


def print_info(message: str) -> None:
    """Print info message in cyan.

    Args:
        message: Info message
    """
    sys.stderr.write(f"{Colors.CYAN}ℹ {message}{Colors.RESET}\n")
