import time
import json
from agent.api_client import client
from agent.tools import registry
from agent.memory import brain
from agent.logger_config import logger
import sys
import os

# ================= 配置区 =================
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen3.5-35B-A3B").strip(chr(34))
TASK_TYPE = "audit"
MAX_STEPS = int(os.getenv("MAX_STEPS", "20"))



# ================= 核心逻辑 =================

def sanitize_observation(data, tool_name, args):
    """
    【防御性编程】清洗脏数据并强制关联标签
    """
    str_data = str(data)

    # 1. 乱码检查
    import re
    if len(str_data) > 30 and re.match(r'^[a-zA-Z0-9]{20,}$', str_data):
        logger.error(f"❌ 检测到工具 {tool_name} 返回乱码数据")
        return f"⚠️ [System Error] 工具 {tool_name} 返回数据编码异常，疑似文件损坏。"

    # 2. 标签化增强 (Anchoring)
    if tool_name == "read_file_tool":
        file_path = args.get("file_path", "未知路径")
        return f"【文件读取报告】\n- 目标文件: {file_path}\n- 原始内容: \n---\n{str_data}\n---"

    return f"【工具 {tool_name} 执行结果】: {str_data}"


def validate_fencing_token(incoming_token: int):
    """
    预留的栅栏令牌校验位
    """
    latest_token = brain.get_latest_token_from_db()

    if incoming_token < latest_token:
        # 说明这个指令是基于“过时的信息”生成的
        logger.error(f"❌ 拒绝执行：检测到过时的指令 (Token {incoming_token} < {latest_token})")
        return False
    return True

def _inject_rag_results(task_id, query_text=None):
    """RAG bridge: search KB using document/query text and inject hits into semantic_memory."""
    try:
        from agent.knowledge_base import kb as _kb
        import hashlib as _hl

        if not query_text:
            cursor = brain.conn.execute(
                "SELECT content FROM episodic_memory WHERE task_id = ? AND role = 'user' ORDER BY id DESC LIMIT 1",
                (task_id,),
            )
            row = cursor.fetchone()
            if not row or not row[0]:
                return
            query_text = row[0]

        chunks = _kb.chunk_text(str(query_text), chunk_size=500, overlap=100)
        queries = [c["text"] for c in chunks[:5]] if chunks else [str(query_text)]

        seen = set()
        for q in queries:
            hits = _kb.search(q, top_k=3)
            for hit in hits:
                if hit in seen:
                    continue
                seen.add(hit)
                brain.save_semantic(
                    "rag_" + _hl.md5(hit.encode()).hexdigest()[:8], hit
                )
    except Exception:
        pass  # RAG is best-effort, never block the main loop


def _safe_parse_args(raw_args):
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            return json.loads(raw_args)
        except json.JSONDecodeError:
            return {}
    return {}


def _is_valid_file_content(t_name, raw_obs):
    if t_name != "read_file_tool" or not isinstance(raw_obs, str):
        return False
    error_prefixes = (
        "Access denied:",
        "Error reading file:",
        "file is empty, garbled, or does not exist",
    )
    return bool(raw_obs.strip()) and not raw_obs.startswith(error_prefixes)


def run_agent_loop(user_input, task_id: str ):
    """
    【自主推理引擎】整合日志、记忆与 Qwen 3.5
    """

    brain.save_episodic(task_id, "user", user_input)
    _inject_rag_results(task_id, query_text=user_input)

    logger.info(f"🚀 === 智能审计任务启动 | ID: {task_id} ===")

    step = 0
    while step < MAX_STEPS:
        step += 1
        logger.info(f"🔍 [Step {step}] 正在构建全脑上下文...")

        # 1. 提取多维记忆 (SOP + Semantic + Sensory + Episodic)
        context = brain.get_full_context(task_id, TASK_TYPE)

        try:
            # 2. 发起 Qwen 推理
            start_time = time.time()
            response = client.chat.completions.create(
                model=MODEL_NAME,
                messages=context,
                tools=registry.tools_metadata,
                tool_choice="auto",
                temperature=0.2
            )
            duration = time.time() - start_time
            logger.info(f"⏱️ Qwen 推理完成 | 耗时: {duration:.2f}s")

            msg = response.choices[0].message

            # --- 分支 A: 调用工具 ---
            if msg.tool_calls:
                thought = msg.content or ""
                logger.info(f"💭 Qwen 思考: {thought or '正在分析文件状态以进行下一步审计...'}")

                tool_calls_payload = []
                tc_ids = []
                for idx, tc in enumerate(msg.tool_calls):
                    raw_id = getattr(tc, "id", None)
                    tc_id = raw_id if isinstance(raw_id, str) and raw_id else f"call_{step}_{idx}"
                    tc_ids.append(tc_id)
                    raw_args = tc.function.arguments
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                    tool_calls_payload.append({
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": args_str,
                        },
                    })

                brain.save_episodic(task_id, "assistant", thought, tool_calls=tool_calls_payload)

                for tool_call, tc_id in zip(msg.tool_calls, tc_ids):
                    t_name = tool_call.function.name
                    t_args = _safe_parse_args(tool_call.function.arguments)

                    if not validate_fencing_token(step):
                        logger.warning("instruction outdated, skip tool call")
                        brain.save_episodic(
                            task_id,
                            "tool",
                            "⚠️ 检测到过期指令 (Fencing Token 校验未通过)，已跳过执行。",
                            tool_call_id=tc_id,
                        )
                        continue
                    logger.warning(f"🛠️ [Action] 执行工具: {t_name} | 参数: {t_args}")

                    # 执行工具
                    raw_obs = registry.handle(tool_call)

                    # 感知记忆同步 & 基于文档内容触发 RAG 检索
                    if t_name == "list_files":
                        brain.save_sensory(
                            task_id,
                            f"目录 {t_args.get('directory', '')} 扫描结果: {raw_obs}",
                        )
                    elif _is_valid_file_content(t_name, raw_obs):
                        if str(raw_obs).startswith("[Fingerprint Alert"):
                            brain.save_sensory(
                                task_id,
                                f"文件指纹变更告警: {t_args.get('file_path', '')}",
                            )
                        _inject_rag_results(task_id, query_text=raw_obs)

                    # 标签化清洗
                    clean_obs = sanitize_observation(raw_obs, t_name, t_args)

                    # 存入 Observation 记忆（绑定 tool_call_id）
                    brain.save_episodic(task_id, "tool", clean_obs, tool_call_id=tc_id)
                    logger.debug(f"👁️ [Observation] 记忆已更新 (长度: {len(clean_obs)})")

                continue  # 继续下一轮 Reasoning Loop

            # --- 分支 B: 任务终结 ---
            else:
                final_res = msg.content
                logger.info("✅ [Success] Agent 已给出最终审计报告。")
                brain.save_episodic(task_id, "assistant", final_res)
                print(f"\n--- 最终审计报告 ---\n{final_res}\n")
                break

        except Exception as e:
            logger.error(f"💥 循环发生崩溃: {str(e)}", exc_info=True)
            break

    if step >= MAX_STEPS:
        logger.error("🛑 达到推理步数上限 (Max Steps)，任务强行终止。")

    # 3. 记忆自维护
    brain.auto_compress(task_id, task_type=TASK_TYPE)
    logger.info(f"💾 任务 {task_id} 记忆已压缩归档。")


def start_interactive_session():
    # 生成一个固定的 Session ID，代表这次对话
    session_id = f"session_{int(time.time())}"
    logger.info(f"✨ 交互式会话已开启 | Session: {session_id}")

    # ---- RAG tools (registry.add, no decorator) ----
    from agent.knowledge_base import kb as _kb2

    def _search_kb(query: str):
        """Semantic search in the audit rule knowledge base."""
        results = _kb2.search(query, top_k=3)
        if not results:
            return "no matching rules found."
        lines = [f"{i+1}. {r}" for i, r in enumerate(results)]
        return "[KB Search Results]" + chr(10) + chr(10).join(lines)

    def _ingest_to_kb(file_path: str):
        """Chunk and ingest a document into the knowledge base."""
        from agent.utils import safe_read_file
        content_val = safe_read_file(file_path)
        if not content_val:
            return "cannot read file: " + file_path
        count = _kb2.ingest_document(file_path, content_val)
        return "ingested " + str(count) + " chunks from " + file_path + " into knowledge base."

    registry.add(_search_kb, name="search_knowledge_base")
    registry.add(_ingest_to_kb, name="ingest_document_to_kb")
    logger.info("tools: " + str([t[0] for t in registry.list_tools()]))

    brain.save_procedural("audit", """
    1. 执行 list_files 获取目录下的所有文件名。
    2. 【关键】对于列表中的每一个文件，必须依次调用 read_file_tool 读取内容。
    3. 严禁只读取一个文件就结束。
    4. 在读取完所有文件并对比语义禁词库后，给出汇总审计报告。
    5. 只有当目录下所有文件都处理完毕，才输出最终结论。
    """)
    print("🤖 Agent: 您好！我是您的文案审计助手。您可以输入需求（如：审计 inputs 目录），或者直接跟我聊天。")

    while True:
        time.sleep(0.1)
        sys.stdout.flush()
        user_input = input("\n👤 You: ").strip()

        if user_input.lower() in ['exit', 'quit', '退出']:
            print("🤖 Agent: 再见！")
            break

        # 调用我们之前的推理引擎，但注意：
        # 这里不要在 run_agent_loop 里重置 task_id，要传入 session_id
        run_agent_loop(user_input, task_id=session_id)

# ================= 启动区 =================
if __name__ == "__main__":
    start_interactive_session()