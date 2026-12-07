"""
公共函数和常量：每个 notebook 开头 `from src.utils import *` 后即可使用。

放在这里的是好几个 notebook 都会用到的东西：
  - 数据路径（自动判断是在 Colab + Google Drive 上，还是在本地）
  - 事件编号常量（ed_id）
  - 事件定义表、事件名对照表
  - 读取清理后数据的快捷函数、打印单段旅程的函数
"""
import os

import polars as pl

# ============================================================
# 1. 路径
# ============================================================
# 仓库根目录（src/ 的上一级）
REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 在 Colab 上，数据放在 Google Drive 的共享文件夹里。
# 不同组员挂载后的文件夹名不一样（有的带 " (1)"），哪个存在就用哪个。
_DRIVE_CANDIDATES = [
    "/content/drive/MyDrive/STATS 420 Project (1)",
    "/content/drive/MyDrive/STATS 420 Project",
]


def _find_drive_dir():
    # 优先选已经有清理结果（out/journey_events）的文件夹，其次是有原始数据的，最后是任何存在的
    for test in ("out/journey_events", "export.csv", ""):
        for d in _DRIVE_CANDIDATES:
            if os.path.exists(os.path.join(d, test)):
                return d
    return None


DRIVE_DIR = _find_drive_dir()
ON_DRIVE = DRIVE_DIR is not None

if ON_DRIVE:
    # Colab：原始数据在共享文件夹根目录，中间结果在 out/（和之前的 Colab 笔记本完全一致）
    RAW_DIR = DRIVE_DIR
    OUT_DIR = f"{DRIVE_DIR}/out"
else:
    # 本地：原始数据放 data/raw/，中间结果写到 data/processed/（两者都不进 Git）
    RAW_DIR = os.path.join(REPO_DIR, "data", "raw")
    OUT_DIR = os.path.join(REPO_DIR, "data", "processed")

EXPORT_CSV = f"{RAW_DIR}/export.csv"                  # 原始事件日志（4.4 GB，需要另外下载）
# 事件定义表：数据文件夹里有就用它，否则用仓库里自带的那份
DEFS_CSV = f"{RAW_DIR}/event-definitions.csv"
if not os.path.isfile(DEFS_CSV):
    DEFS_CSV = os.path.join(REPO_DIR, "data", "raw", "event-definitions.csv")

SLIM_PATH = f"{OUT_DIR}/events_slim.parquet"          # 【清理 3】输出
JOURNEYS_PATH = f"{OUT_DIR}/journeys.parquet"         # 【清理 4】输出
EVENTS_DIR = f"{OUT_DIR}/journey_events"              # 【清理 5】输出（8 个分桶文件）
SUMMARY_PATH = f"{OUT_DIR}/journey_summary.parquet"   # 02_eda【变量 1】输出
FIG_DIR = f"{OUT_DIR}/figures"                        # 04_figures 输出的图

# ============================================================
# 2. 全局参数和事件编号
# ============================================================
# 所有旅程按 journey_id % N_BUCKETS 分成 8 份分别处理，避免一次把 6500 万行读进内存
N_BUCKETS = 8
# 一段旅程 = 一个 (customer_id, account_id) 组合
KEY = ["customer_id", "account_id"]
# 作业规定：没有 order_shipped 且 ≥60 天没有活动 → 失败
INACTIVE_DAYS = 60

# 事件编号 ed_id（1、24 不在 event-definitions.csv 里，已在 export.csv 的 event_name 列核对过）
PROMO = 1              # promotion_created（处理变量）
CAMPAIGN_EMAIL = 24    # campaignemail_clicked
ORDER = [7, 18]        # place_order_web / place_order_phone（里程碑 2）
DOWNPAY = [8, 25]      # place_downpayment / place_downpayment_phone（里程碑 4）
DP_RECEIVED = 26       # account_downpaymentreceived
CLEARED = 27           # account_downpaymentcleared（里程碑 5）
SHIP = 28              # order_shipped（里程碑 6，成功的定义）
ACTIVATED = 29         # 激活账户（里程碑 3）

# 8 个分桶文件的路径。每段旅程只在一个文件里，所以“逐个文件统计再加总”= 整体统计，而且省内存
PARTS = [f"{EVENTS_DIR}/part_{b}.parquet" for b in range(N_BUCKETS)]


def ensure_out_dirs():
    """建好输出文件夹（已经存在就跳过）"""
    os.makedirs(EVENTS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)


# ============================================================
# 3. 事件定义表
# ============================================================
def load_event_definitions():
    """读入 event-definitions.csv（很小，约 30 行）。文件有 UTF-8 BOM，polars 会自动处理。"""
    return pl.read_csv(DEFS_CSV)


def build_defs(event_definition):
    """
    整理事件定义表 defs：每种事件属于哪个阶段（stage）、是第几个里程碑（milestone_number）。
    【清理 5】会把它 join 到每一行事件上。
    """
    return (
        event_definition
          # 只保留需要的三列，并统一类型：
          #   event_definition_id → 改名 ed_id，转成 UInt8（省内存），和 export.csv 的 ed_id 对应
          #   milestone_number：只有 6 种关键事件有值（1 获批 … 6 发货），其余为 null
          .select(pl.col("event_definition_id").cast(pl.UInt8).alias("ed_id"),
                  pl.col("milestone_number").cast(pl.Int64),
                  pl.col("stage").cast(pl.String))
          # 定义文件里缺了两种事件，手动补上：
          #   ed_id 1  = promotion_created     → 阶段记为 "Promotion"
          #   ed_id 24 = campaignemail_clicked → 归入 "Discover" 阶段
          .vstack(pl.DataFrame(
              {"ed_id": [PROMO, CAMPAIGN_EMAIL], "milestone_number": [None, None],
               "stage": ["Promotion", "Discover"]},
              schema={"ed_id": pl.UInt8, "milestone_number": pl.Int64, "stage": pl.String}))
          # stage 只有几种取值，转成 Categorical 更省内存
          .with_columns(pl.col("stage").cast(pl.Categorical))
    )


def event_names(event_definition):
    """事件编号 → 事件名的对照表（包括定义文件里没有的 1、24）"""
    # 按位置取第一列作为事件名，避免列名带 BOM 字符时取不到
    names = event_definition.select(
        pl.col("event_definition_id").cast(pl.UInt8).alias("ed_id"),
        pl.nth(0).cast(pl.String).alias("event_name"),
    )
    extra = pl.DataFrame(
        {"ed_id": [PROMO, CAMPAIGN_EMAIL], "event_name": ["promotion_created", "campaignemail_clicked"]},
        schema={"ed_id": pl.UInt8, "event_name": pl.String},
    )
    return pl.concat([names, extra])


# ============================================================
# 4. 读取清理后的数据
# ============================================================
def scan_events():
    """lazy 读取【清理 5】的全部 8 个分桶文件（不会一次读进内存）"""
    return pl.scan_parquet(f"{EVENTS_DIR}/*.parquet")


def data_end():
    """数据里最后一个时间戳，当作“今天”（用来判断 60 天不活动）"""
    return scan_events().select(pl.col("ts").max()).collect().item()


def show_journey(jid, jt, name_map, title=""):
    """按时间顺序打印一段旅程的每个事件。jt 是 journey_summary 表，name_map 来自 event_names()"""
    b = jid % N_BUCKETS   # journey_id 所在的分桶文件
    j = (pl.scan_parquet(PARTS[b]).filter(pl.col("journey_id") == jid).collect()
           .join(name_map, on="ed_id", how="left")
           .select("step", pl.col("ts").dt.strftime("%Y-%m-%d %H:%M").alias("time"),
                   pl.col("days_since_start").round(1).alias("day"),
                   pl.col("stage").cast(pl.String), "milestone_number", "event_name")
           .sort("step"))
    info = jt.filter(pl.col("journey_id") == jid).row(0, named=True)
    print(f"\n===== {title}：journey_id={jid}，结果={info['outcome']}，"
          f"{info['n_events']} 个事件，收到 {info['n_promo']} 次促销 =====")
    with pl.Config(tbl_rows=-1, fmt_str_lengths=40, tbl_hide_dataframe_shape=True):
        print(j)
