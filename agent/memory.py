import os
import sqlite3
import json
from datetime import datetime
import hashlib
from agent.api_client import client

class UnifiedAgentMemory:
    def __init__(self, client, db_path="agent_brain.db"):
        self.client = client
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self._init_db()

    def _init_db(self):
        """一次性初始化所有脑区表"""
        # 1. 情景记忆表 (Episodic)
        self.conn.execute('''CREATE TABLE IF NOT EXISTS episodic_memory
            (id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, role TEXT, content TEXT,
             tool_calls TEXT, tool_call_id TEXT,
             is_compressed INTEGER DEFAULT 0, timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')

        # 兼容老数据库结构：按需补充新列
        cols = {row[1] for row in self.conn.execute("PRAGMA table_info(episodic_memory)").fetchall()}
        if "tool_calls" not in cols:
            self.conn.execute("ALTER TABLE episodic_memory ADD COLUMN tool_calls TEXT")
        if "tool_call_id" not in cols:
            self.conn.execute("ALTER TABLE episodic_memory ADD COLUMN tool_call_id TEXT")

        # 2. 语义记忆表 (Semantic)
        self.conn.execute('''CREATE TABLE IF NOT EXISTS semantic_memory
            (id INTEGER PRIMARY KEY AUTOINCREMENT, entity TEXT UNIQUE, fact TEXT, 
             update_time DATETIME DEFAULT CURRENT_TIMESTAMP)''')

        # 3. 程序性记忆表 (Procedural)
        self.conn.execute('''CREATE TABLE IF NOT EXISTS procedural_memory
            (id INTEGER PRIMARY KEY AUTOINCREMENT, task_type TEXT UNIQUE, sop_steps TEXT)''')

        # 4. 感知记忆表 (Sensory)
        self.conn.execute('''CREATE TABLE IF NOT EXISTS sensory_memory
            (id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT, raw_summary TEXT, 
             timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')

        # Fingerprinting
        self.conn.execute('''CREATE TABLE IF NOT EXISTS file_snapshots(
        file_path TEXT PRIMARY KEY, hash TEXT NOT NULL, last_synced TIMESTAMP DEFAULT CURRENT_TIMESTAMP, version INTEGER DEFAULT 1)'''
        )

        # Fencing Token
        self.conn.execute('''
            CREATE TABLE IF NOT EXISTS global_state (
                key TEXT PRIMARY KEY,
                last_fencing_token INTEGER DEFAULT 0
            )
        ''')

        self.conn.commit()

    # --- 统一写入接口 ---
    def save_episodic(self, task_id, role, content, tool_calls=None, tool_call_id=None):
        serialized_calls = json.dumps(tool_calls, ensure_ascii=False) if tool_calls is not None else None
        self.conn.execute(
            "INSERT INTO episodic_memory (task_id, role, content, tool_calls, tool_call_id) VALUES (?, ?, ?, ?, ?)",
            (task_id, role, content, serialized_calls, tool_call_id),
        )
        self.conn.commit()

    def save_semantic(self, entity, fact):
        """AI 发现新规则时调用"""
        self.conn.execute("INSERT OR REPLACE INTO semantic_memory (entity, fact) VALUES (?, ?)", (entity, fact))
        self.conn.commit()

    def save_procedural(self, task_type, sop_steps):
        """开发者预设或 AI 总结流程时调用"""
        self.conn.execute("INSERT OR REPLACE INTO procedural_memory (task_type, sop_steps) VALUES (?, ?)",
                          (task_type, sop_steps))
        self.conn.commit()

    def save_sensory(self, task_id, summary):
        """感知工具（如 list_files）返回结果时调用"""
        self.conn.execute("INSERT INTO sensory_memory (task_id, raw_summary) VALUES (?, ?)", (task_id, summary))
        self.conn.commit()

    # --- 核心：记忆提取与全脑压缩逻辑 ---
    def get_full_context(self, task_id, task_type="audit"):
        # A. 提取活跃情景（保留标准 Function Calling 的 tool_calls / tool_call_id）
        cursor = self.conn.execute(
            "SELECT role, content, tool_calls, tool_call_id FROM episodic_memory "
            "WHERE task_id = ? AND is_compressed = 0 ORDER BY id ASC",
            (task_id,),
        )
        episodic = []
        for role, content, raw_tool_calls, tool_call_id in cursor.fetchall():
            msg = {"role": role, "content": (content if content is not None else "")}
            if raw_tool_calls:
                try:
                    msg["tool_calls"] = json.loads(raw_tool_calls)
                except Exception:
                    pass
            if tool_call_id:
                msg["tool_call_id"] = tool_call_id
            episodic.append(msg)

        # B. 提取知识 (安全提取)
        rows = self.conn.execute("SELECT fact FROM semantic_memory").fetchall()
        knowledge = [row[0] for row in rows] if rows else ["暂无特定背景知识"]

        # C. 提取 SOP (安全提取)
        sop_row = self.conn.execute("SELECT sop_steps FROM procedural_memory WHERE task_type = ?",
                                    (task_type,)).fetchone()
        sop_text = sop_row[0] if sop_row else "标准作业程序未定义。"

        # D. 提取感知 (安全提取)
        sensory_row = self.conn.execute(
            "SELECT raw_summary FROM sensory_memory WHERE task_id = ? ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
        sensory_text = sensory_row[0] if sensory_row else "当前环境未扫描。"

        system_content =f"""
        你是一个具备全脑记忆的审计专家。
        【操作规程 (SOP)】: {sop_text}
        【核心知识 (Semantic)】: {knowledge}
        【当前环境 (Sensory)】: {sensory_text}
        
        重要指令：
        1. 请检查对话历史，如果已经调用过某个工具并得到了结果，严禁重复调用相同参数的工具。
        2. 当你获得文案内容后，必须立即结合【核心知识】进行对比，并给出最终审计结论。
        3. 如果任务已完成，请直接回复结论，不要再输出“需要执行工具”。
        """
        return [{"role": "system", "content": system_content}] + episodic

    def auto_compress(self, task_id, threshold=10, task_type="audit"):
        """记忆压缩专家"""
        count = self.conn.execute("SELECT COUNT(*) FROM episodic_memory WHERE task_id = ? AND is_compressed = 0",
                                  (task_id,)).fetchone()[0]
        if count >= threshold:
            print(f"🧹 [Brain] 活跃记忆过多 ({count}条)，正在生成阶段性总结...")
            active_msgs = self.get_full_context(task_id, task_type=task_type)[1:]
            model_name = os.getenv("MODEL_NAME", "Qwen/Qwen3.5-35B-A3B").strip('"')

            # 使用更快的模型或参数进行压缩
            response = self.client.chat.completions.create(
                model=model_name,
                messages=[{"role": "system",
                           "content": "你是一个记忆精炼专家。请总结这段任务执行过程，保留已达成的结论和重要的文件路径。"},
                          {"role": "user", "content": json.dumps(active_msgs, ensure_ascii=False)}],
                temperature=0
            )
            summary = response.choices[0].message.content
            try:
                # 归档旧记忆
                self.conn.execute("BEGIN")
                self.conn.execute("UPDATE episodic_memory SET is_compressed = 1 WHERE task_id = ? AND is_compressed = 0",
                                  (task_id,))
                self.save_episodic(task_id, "system", f"【前期任务回顾】：{summary}")
                print("✨ [Brain] 记忆压缩完成。")
            except Exception as e:
                self.conn.rollback()
                print(f"❌ [Memory] 压缩失败: {e}")

    def update_file_snapshot(self, file_path, content):
        """记录文件被读取时的‘瞬间指纹’，并递增版本号"""
        file_hash = hashlib.md5(content.encode('utf-8')).hexdigest()
        with self.conn:
            self.conn.execute(
                """INSERT INTO file_snapshots (file_path, hash, version)
                   VALUES (?, ?, 1)
                   ON CONFLICT(file_path) DO UPDATE SET
                       hash = excluded.hash,
                       last_synced = CURRENT_TIMESTAMP,
                       version = file_snapshots.version + 1""",
                (file_path, file_hash),
            )
    def get_latest_token_from_db(self):
        cursor = self.conn.execute(
            "SELECT last_fencing_token FROM global_state WHERE key = 'main'"
        )
        row = cursor.fetchone()
        return row[0] if row else 0

    def increment_fencing_token(self):
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO global_state (key, last_fencing_token) "
                "VALUES ('main', COALESCE((SELECT last_fencing_token FROM global_state WHERE key = 'main'), 0) + 1)"
            )

    def verify_snapshot(self, file_path, current_content):
        """验证当前内容是否与记忆中的快照一致"""
        new_hash = hashlib.md5(current_content.encode('utf-8')).hexdigest()
        cursor = self.conn.execute("SELECT hash FROM file_snapshots WHERE file_path = ?", (file_path,))
        row = cursor.fetchone()
        if row and row[0] != new_hash:
            return False, row[0] # 指纹不匹配，返回旧哈希
        return True, new_hash    # 匹配

brain = UnifiedAgentMemory(client=client)
