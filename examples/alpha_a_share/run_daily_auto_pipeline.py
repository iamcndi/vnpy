"""
日频自动流水线入口（与 sim_auto_daily 相同）

  更新日线 → 算信号并落盘 → 对「模拟_自动」预览/执行利弗莫尔指令。

用法:
  .venv/bin/python examples/alpha_a_share/run_daily_auto_pipeline.py
  .venv/bin/python examples/alpha_a_share/run_daily_auto_pipeline.py --execute
"""

from __future__ import annotations

from sim_auto_daily import main

if __name__ == "__main__":
    main()
