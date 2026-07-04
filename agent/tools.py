import json, os, inspect
from typing import get_type_hints
from agent.logger_config import logger
from agent.memory import brain

class ToolRegistry:
    def __init__(self):
        self.tools_metadata = []
        self.functions = {}

    def register(self, func):
        name = func.__name__
        doc = func.__doc__ or "no description"

        sig = inspect.signature(func)
        type_hints = get_type_hints(func)
        type_map = {
            str: "string", int: "integer", float: "number",
            bool: "boolean", list: "array", dict: "object",
        }
        properties = {}
        required_params = []
        for param_name, param in sig.parameters.items():
            arg_type = type_hints.get(param_name, str)
            json_type = type_map.get(arg_type, "string")
            properties[param_name] = {
                "type": json_type,
                "description": f"parameter {param_name} ({json_type})",
            }
            if param.default == inspect.Parameter.empty:
                required_params.append(param_name)

        tool_definition = {
            "type": "function",
            "function": {
                "name": name,
                "description": doc.strip(),
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required_params,
                },
            },
        }
        self.tools_metadata.append(tool_definition)
        self.functions[name] = func
        return func


    def add(self, func, name=None, description=None):
        """programmatically register a tool function - no decorator needed.

        Usage:
            registry.add(my_func)
            registry.add(my_func, name="custom", description="does X")
        """
        if name:
            func.__name__ = name
        if description:
            func.__doc__ = description
        return self.register(func)

    # ===== 新增：列出已注册工具 =====
    def list_tools(self):
        """return list of (name, description) for all registered tools."""
        result = []
        for meta in self.tools_metadata:
            f = meta["function"]
            result.append((f["name"], f["description"]))
        return result

    def handle(self, tool_call):
        """Dispatch an OpenAI-style tool_call object to its registered function."""
        func_name = tool_call.function.name
        if func_name not in self.functions:
            logger.error(f"未定义工具: {func_name}")
            return f"Error: 未定义工具 '{func_name}'"

        try:
            raw_args = tool_call.function.arguments
            if isinstance(raw_args, str):
                args = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            return self.functions[func_name](**args)
        except Exception as e:
            logger.error(f"工具 {func_name} 执行失败: {e}")
            return f"Error executing {func_name}: {str(e)}"


registry = ToolRegistry()

@registry.register
def read_file_tool(file_path: str):
    """read local document file"""
    from agent.utils import safe_read_file
    try:
        # Normalize common prefixes LLM may prepend when calling relative to inputs/
        normalized = file_path.replace("\\", "/")
        for prefix in ("agent/inputs/", "inputs/"):
            if normalized.startswith(prefix):
                normalized = normalized[len(prefix):]
                break

        content = safe_read_file(normalized)
        if content is not None:
            is_unchanged, prev_hash = brain.verify_snapshot(file_path, content)
            brain.update_file_snapshot(file_path, content)
            logger.debug(f"[Fingerprint]: Captured snapshot for {file_path}")
            if not is_unchanged:
                logger.warning(f"[Fingerprint]: 检测到文件变更 {file_path} (旧指纹: {prev_hash})")
                return f"[Fingerprint Alert: 文件内容自上次读取后发生变更，请重新核查]\n{content}"
            return content
        return "file is empty, garbled, or does not exist"
    except PermissionError as e:
        return f"Access denied: {str(e)}"
    except Exception as e:
        return f"Error reading file: {str(e)}"

@registry.register
def list_files(directory: str):
    """list files in a directory"""
    from agent.utils import is_ignored
    try:
        entries = sorted(
            name for name in os.listdir(directory)
            if not is_ignored(os.path.join(directory, name)) and not is_ignored(name)
        )
        return str(entries)
    except Exception as e:
        return str(e)

@registry.register
def get_current_time():
    """get current system time for document timeliness checks"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
