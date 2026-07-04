import os
import re
import fnmatch
from typing import Optional


def is_ignored(file_path: str) -> bool:
    """Check whether file_path matches any rule in .agentignore."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    ignore_path = os.path.join(project_root, ".agentignore")
    ignore_list = []
    if os.path.exists(ignore_path):
        with open(ignore_path, "r", encoding="utf-8") as f:
            ignore_list = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    norm_path = file_path.replace("\\", "/")
    base_name = os.path.basename(norm_path)
    for pattern in ignore_list:
        if fnmatch.fnmatch(norm_path, pattern) or fnmatch.fnmatch(base_name, pattern):
            return True
    return False


def _is_garbled(content: str) -> bool:
    """Detect random alphanumeric noise longer than 30 characters."""
    stripped = content.strip()
    return len(stripped) > 30 and bool(re.match(r'^[a-zA-Z0-9]+$', stripped))


def safe_read_file(file_path: str, base_dir: Optional[str] = None) -> Optional[str]:
    """Safely read a file inside base_dir (defaults to agent/inputs).

    Raises PermissionError on path traversal, sandbox escape, or .agentignore match.
    Returns None if the file does not exist, cannot be decoded, or looks garbled.
    """
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "inputs")

    real_base = os.path.realpath(base_dir)
    target_path = os.path.join(real_base, file_path)
    real_target = os.path.realpath(target_path)

    try:
        in_sandbox = os.path.commonpath([real_base, real_target]) == real_base
    except ValueError:
        # Different drives on Windows (e.g., C:\ vs D:\)
        in_sandbox = False

    if not in_sandbox:
        raise PermissionError(f"安全防御：禁止越权访问路径 '{file_path}'")

    if is_ignored(file_path):
        raise PermissionError(f"安全防御：路径 '{file_path}' 命中 .agentignore 规则")

    if not os.path.isfile(real_target):
        return None

    content = None
    for encoding in ("utf-8", "gbk"):
        try:
            with open(real_target, "r", encoding=encoding) as f:
                content = f.read()
            break
        except UnicodeDecodeError:
            continue
        except Exception:
            return None

    if content is None or _is_garbled(content):
        return None

    return content
