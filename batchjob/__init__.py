"""本地文件批量推理作业系统。

核心保证：
  * 内容寻址的稳定标识（ids / input）
  * 两种分片策略与世代隔离（sharding / manifest / store）
  * 晚到分片不覆盖、崩溃只重跑未落盘或校验失败记录（store / runner）
  * 输入替换与模型切换的显式世代策略（runner.DriftError / cli）
"""

__version__ = "0.1.0"
