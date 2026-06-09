"""
用法（在项目根目录执行）:
    python server/reset_db.py

或在 server/ 目录内执行:
    python reset_db.py
"""
import sys
import os

# 把 server/ 目录加到模块搜索路径，确保能找到 database.db
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from database.db import reset_db


def main() -> None:
    print("⚠️  即将清空数据库（users / user_agents / user_threads）...")
    reset_db()
    print("✅  数据库已重置，所有数据已删除。")


if __name__ == "__main__":
    main()
