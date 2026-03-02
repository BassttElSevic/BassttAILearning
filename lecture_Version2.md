# 🎓 AI 记忆系统开发 —— 十节课学习笔记

> 学生：BassttElSevic
> 日期：2026-03-02
> 项目：AI 多角色记忆系统

---

## 目录

- [第一课：基础 API 调用（非流式）](#第一课基础-api-调用非流式)
- [第二课：System / User / Assistant 角色](#第二课system--user--assistant-角色)
- [第三课：多轮对话](#第三课多轮对话)
- [第四课（补充）：流式输出的逐块接收](#第四课补充流式输出的逐块接收)
- [加课：什么是 chunk](#加课什么是-chunk)
- [加课：choices\[0\] 到底是什么](#加课choices0-到底是什么)
- [第六课：FAISS 最基础的向量检索](#第六课faiss-最基础的向量检索)
- [加课：索引 Index 到底是干什么的](#加课索引-index-到底是干什么的)
- [加课：三种索引的整理方式](#加课三种索引的整理方式)
- [GPU vs CPU：FAISS 的 GPU 加速](#gpu-vs-cpufaiss-的-gpu-加速)
- [第七课：余弦相似度检索](#第七课余弦相似度检索)
- [第八课：用真实文本做语义检索](#第八课用真实文本做语义检索)
- [加课：SentenceTransformer 如何把文字变成数字](#加课sentencetransformer-如何把文字变成数字)
- [加课：Transformer 的12轮交流到底在干什么](#加课transformer-的12轮交流到底在干什么)
- [加课：Transformer 的重点不是计算是架构](#加课transformer-的重点不是计算是架构)
- [第十课综合实战——迷你版记忆系统](#第十课综合实战迷你版记忆系统)

---

## 第一课：基础 API 调用（非流式）

### 核心概念

学会用 Python 代码调用大语言模型（LLM）的 API，发送一句话，收到一个完整的回复。

### 关键代码

```python
from openai import OpenAI

client = OpenAI(
    api_key="你的API Key",
    base_url="https://api.deepseek.com"    # DeepSeek 的 API 地址
)

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "user", "content": "你好，请介绍一下你自己"}
    ]
)

print(response.choices[0].message.content)
```

### 要点

| 概念 | 说明 |
|---|---|
| `OpenAI(...)` | 创建一个客户端，用来和 API 通信 |
| `api_key` | 你的身份凭证，像钥匙一样 |
| `base_url` | API 的地址（不同公司地址不同） |
| `model` | 使用哪个模型（如 `deepseek-chat`） |
| `messages` | 对话内容，是一个列表 |
| `response.choices[0].message.content` | 从返回结果中取出 AI 的回复文字 |

### 非流式的特点

```
用户发送请求 → 等待 AI 全部生成完毕 → 一次性返回完整回复

类比：点外卖，厨房做完所有菜打包好，一次性送过来
优点：代码简单
缺点：等待时间长，用户体验差（看起来像卡住了）
```

---

## 第二课：System / User / Assistant 角色

### 核心概念

API 的 `messages` 列表里，每条消息都有一个 `role`（角色），不同角色有不同的作用。

### 三种角色

| 角色 | 作用 | 类比 |
|---|---|---|
| `system` | 设定 AI 的身份和行为规则 | 导演给演员的剧本 |
| `user` | 用户说的话 | 观众的提问 |
| `assistant` | AI 的回复 | 演员的表演 |

### 关键代码

```python
messages = [
    {"role": "system", "content": "你是一个温柔的猫娘，每句话结尾都要加'喵~'"},
    {"role": "user", "content": "今天天气怎么样？"}
]

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=messages
)

print(response.choices[0].message.content)
# 可能输出："今天天气晴朗，适合出去晒太阳喵~"
```

### 要点

```python
# system prompt 的作用：
# - 设定 AI 的性格、身份、说话风格
# - 设定规则（比如"只用中文回答""回答控制在100字以内"）
# - AI 会在整个对话过程中遵守 system 的设定

# system 放在 messages 列表的最前面
# 一个对话通常只有一条 system 消息
# user 和 assistant 可以有很多条（多轮对话）
```

### 和兄弟架构的关系

```
兄弟架构里的 PromptEngine（提示词引擎）
就是负责构建 system prompt 的模块
把角色设定、记忆信息、规则等拼成一个 system 消息
```

---

## 第三课：多轮对话

### 核心概念

AI 本身没有记忆，每次调用 API 都是独立的。要实现"多轮对话"，需要**把之前的对话历史全部发给 API**。

### 关键代码

```python
messages = [
    {"role": "system", "content": "你是一个友好的助手"},
    {"role": "user", "content": "我叫小明"},
    {"role": "assistant", "content": "你好小明！很高兴认识你！"},
    {"role": "user", "content": "我叫什么名字？"},
]

response = client.chat.completions.create(
    model="deepseek-chat",
    messages=messages
)

print(response.choices[0].message.content)
# 输出："你叫小明呀！"  ← AI "记住"了，因为之前的对话都发过去了
```

### 多轮对话的原理

```
第1轮：
  发送：[system, user("我叫小明")]
  收到：assistant("你好小明！")

第2轮：
  发送：[system, user("我叫小明"), assistant("你好小明！"), user("我叫什么？")]
  收到：assistant("你叫小明！")
  ↑ 把之前所有对话都带上了！

第3轮：
  发送：[system, 第1轮user, 第1轮assistant, 第2轮user, 第2轮assistant, 第3轮user]
  收到：assistant("...")
  ↑ 历史越来越长！
```

### 要点

```python
# AI 不是真的"记住"了，而是你每次都把历史发给它
# 就像一个失忆的人，每次见面你都把之前的聊天记录给他看
# 他读完就���道之前聊了什么

# 问题：历史越来越长 → token 越来越多 → 费用越来越贵 → 最终超出长度限制
# 解决方案：就是你兄弟架构里的记忆系统！
#   不发全部历史，而是检索最相关的记忆片段发过去
```

### 和兄弟架构的关系

```
多轮对话的问题：
  历史太长 → 塞不下 → 前面的对话被丢掉 → AI "失忆"

兄弟的解决方案：
  不存完整历史，而是把对话存进向量数据库（FAISS）
  每次只检索最相关的几条记忆
  这样 AI 既能"记住"重要的事，又不会超出长度限制

这就是为什么我们要学 FAISS 和向量检索！
```

---

## 第四课（补充）：流式输出的逐块接收

### 我的提问

> 讲解 `print("🤖 ", end="")` 以及 `for chunk in response` 那段流式输出代码

### 核心概念：流式 vs 非流式

| 方式 | 行为 | 类比 |
|---|---|---|
| 非流式 `stream=False` | 等 AI 全部说完，一次性返回 | 厨房做完所有菜，一起端上来 |
| 流式 `stream=True` | AI 边说边传，一块一块返回 | 厨房做好一道就端上来一道 |

### 关键代码逐行解析

```python
# 打印表情，不换行（end="" 的作用）
print("🤖 ", end="")

# 一块一块接收 AI 的回复
for chunk in response:
    content = chunk.choices[0].delta.content   # 取出这块的文字
    if content:                                # 跳过空的块
        print(content, end="", flush=True)     # 立即显示，不换行

print()  # 最后换行
```

### 三个重要参数

| 参数 | 作用 | 记忆口诀 |
|---|---|---|
| `end=""` | 打印后不换行 | 接着写 |
| `flush=True` | 立即显示，不缓冲 | 别攒着 |
| `print()` 无参数 | 只打印一个换行 | 收尾 |

### print 的 end 参数详解

```python
# 默认 end="\n"（换行）
print("你好")
print("世界")
# 输出：
# 你好
# 世界

# end="" 不换行
print("你好", end="")
print("世界")
# 输出：
# 你好世界

# end 可以是任何字符串
print("苹果", end="、")
print("香蕉", end="、")
print("橘子")
# 输出：
# 苹果、香蕉、橘子
```

### flush 的作用

```python
# flush=False（默认）：Python 先攒在缓冲区，攒够了再显示
# flush=True：每次 print 都立即显示到屏幕上

# 没有 flush 时：可能要等很久才突然全部出现
# 有 flush 时：每个字都立即蹦出来，像打字一样
```

### 完整执行过程模拟

```
执行：print("🤖 ", end="")    →  屏幕：🤖 █
循环1：content = "从"          →  屏幕：🤖 从█
循环2：content = "前有"        →  屏幕：🤖 从前有█
循环3：content = None          →  跳过
循环4：content = "座山，"      →  屏幕：🤖 从前有座山，█
循环5：content = "山上有座庙"  →  屏幕：🤖 从前有座山，山上有座庙█
结束：print()                  →  屏幕：🤖 从前有座山，山上有座庙（换行）
```

---

## 加课：什么是 chunk

### 我的提问

> chunk 是什么？请详细讲解，`chunk.choices[0].delta.content` 有点复杂，我看不懂

### chunk 的本质

**chunk = AI 返回的一小块数据包**，里面装着 AI 吐出来的一小段文字。

类比：微信聊天
- 非流式 = 朋友打完一整段话再发
- 流式 = 朋友打几个字就发一条
- **每一条小消息就是一个 chunk**

### chunk 的真实结构

运行代码后看到的 chunk 长这样（已整理格式）：

```python
ChatCompletionChunk(
    id='2d46f310-4030-488f-80fb-1fe9877f51c6',    # 请求编号 → 不用管
    choices=[                                       # 选项列表 → 只看这个
        Choice(
            delta=ChoiceDelta(
                content='动',                       # ⭐ 这块的文字！只要这个！
                function_call=None,                 # 不用管
                refusal=None,                       # 不用管
                role=None,                          # 不用管
                tool_calls=None,                    # 不用管
            ),
            finish_reason=None,                     # 不用管
            index=0,                                # 不用管
            logprobs=None,                          # 不用管
        )
    ],
    created=1772450944,                             # 时间戳 → 不用管
    model='deepseek-chat',                          # 模型名 → 不用管
    object='chat.completion.chunk',                 # 类型标识 → 不用管
    service_tier=None,                              # 不用管
    system_fingerprint='fp_eaab8d114b_...',         # 不用管
    usage=None,                                     # 不用管
)
```

### 20多个字，只需要1个

```
chunk（整个数据包）
├── id              ← 不用管
├── created         ← 不用管
├── model           ← 不用管
├── 一堆其他东西...  ← 全都不用管
└── choices = [ ... ]
        └── [0]
              └── delta
                    └── content = "动"  ← ⭐ 就要这个！
```

提取方式：`chunk.choices[0].delta.content`

### delta vs message

```python
# 非流式：response.choices[0].message.content  ← 完整消息
# 流式：  chunk.choices[0].delta.content        ← 一小块增量

# delta 是数学术语，意思是"增量、变化的部分"
# 把所有 delta 拼起来 = 完整的 message
```

### 我的感慨

> "原来流返回一个 Chunk 这么复杂吗？好可怕"

老师回复：**看起来吓人，但只需要关心 content 那一个字段。就像买手机，盒子里有充电器、说明书、保修卡、贴纸、取卡针... 你只要手机就行。**

---

## 加课：choices[0] 到底是什么

### 我的提问

> 先讲讲 choices[0] 是干什么的，为啥我没看到 choice 这个数组？

### 解答

`choices` 是一个列表（方括号 `[]` 包裹），虽然里面通常只有1个元素，但它就是个列表。

```python
# 就像一个托盘上只放了1个碗
# 虽然只有1个碗，但你还是要说"拿托盘上的第1个碗"
tray = ["红烧肉盖饭"]
print(tray[0])            # "红烧肉盖饭" ← 要用 [0]
```

### 什么时候 choices 里有多个？

```python
# 当你传 n=3 时，AI 会一次生成3个不同的回答
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[{"role": "user", "content": "讲个笑话"}],
    n=3,     # 生成3个回答
)

# choices 里就有3个了：
# choices[0].message.content  → 笑话A
# choices[1].message.content  → 笑话B
# choices[2].message.content  → 笑话C

# 99% 的情况下我们不传 n（默认 n=1）
# 所以 choices 里永远只有1个，用 [0] 取就行
```

---

## 第六课：FAISS 最基础的向量检索

### 核心概念：什么是向量检索？

**用一句话概括：你给 FAISS 一堆数字，再给它一个新数字，它告诉你"哪些旧数字和这个新的最接近"。**

### 用生活例子理解

图书管理员场景：
- 图书馆有5本书
- 读者说"我想找关于运动的书"
- 管理员根据"相关程度"推荐

FAISS 做的就是这件事，只不过用数字来判断"相关不相关"。

### 把文字变成数字（向量）

```python
#              [开心, 难过, 愤怒, 平静]
# 记忆0:       [1.0, 0.0, 0.0, 0.0]   ← 纯开心
# 记忆1:       [0.9, 0.1, 0.0, 0.0]   ← 主要开心，有点难过
# 记忆2:       [0.0, 1.0, 0.0, 0.0]   ← 纯难���
# 记忆3:       [0.0, 0.0, 1.0, 0.0]   ← 纯愤怒
# 记忆4:       [0.0, 0.0, 0.0, 1.0]   ← 纯平静
```

### 代码四步走

| 步骤 | 代码 | 做了什么 |
|---|---|---|
| 准备数据 | `memories = np.array([...])` | 5条记忆，每条4个数字 |
| 建仓库 | `index = faiss.IndexFlatL2(4)` | 能存4维向量的仓库 |
| 放进去 | `index.add(memories)` | 5条记忆放进仓库 |
| 搜索 | `index.search(query, k=3)` | 找最像的3条 |

### numpy 基础

```python
# np.array() 创建数组，比列表更适合做数学运算
# dtype='float32' 指定数据类型，FAISS 只接受 float32
# .shape 查看形状 → (5, 4) 表示5行4列
```

### L2 距离

```python
# L2 距离 = 两点之间的直线距离
# 距离 = √((a1-a2)² + (b1-b2)² + (c1-c2)² + (d1-d2)²)
# 注意：FAISS 返回的是距离的平方（不开根号）

# 距离越小 = 越相似
```

### 搜索结果

```python
distances, indices = index.search(query, k=3)
# distances = [[0.005, 0.005, 1.805]]   ← 距离（越小越像）
# indices   = [[1, 0, 2]]               ← 编号（第几条记忆）
```

### query 为什么要两层方括号 [[]]？

```python
# 一层 [0.95, 0.05, 0.0, 0.0]      → 一个向量
# 两层 [[0.95, 0.05, 0.0, 0.0]]    → "装着一个向量的袋子"
# FAISS 要求装在袋子里，因为支持一次查多个
```

### indices[0][i] 为什么也是两层？

```python
# 因为结果也是"分组"的
# 查1个向量：indices = [[1, 0, 2]]
# 查2个向量：indices = [[1, 0, 2], [4, 3, 2]]
# indices[0] → 第1个查询的结果
# indices[0][0] → 第1名的编号
```

### f-string 格式化

```python
pi = 3.1415926535
print(f"{pi:.4f}")   # 3.1416 ← 保留4位小数
print(f"{pi:.2f}")   # 3.14   ← 保留2位小数
```

---

## 加课：索引 Index 到底是干什么的

### 我的提问

> 第三段：创建索引（仓库）这个是干嘛的？

### 索引 = 提前整理好数据，让搜索更快

**没有索引**：100万张照片散在地上，一张一张比 → 慢死

**有索引**：照片按类别整理成相册，只在相关相册里找 → 快得多

### 代码解释

```python
d = 4                          # 每个向量有4个数字
index = faiss.IndexFlatL2(d)   # 建一个空仓库

# 此时仓库是空的 → index.ntotal = 0
# 执行 index.add(memories) 后 → index.ntotal = 5
```

### 为什么不能直接循环比较？

5条数据 → 没问题。500万条数据 → 慢到想砸电脑。FAISS 的索引用了数学技巧来加速搜索。

---

## 加课：三种索引的整理方式

### 我的提问

> IndexFlatL2 和 IndexIVFFlat 以及 IndexHNSW 就是这种"分类"的方法吧！他们是咋整理的呢？

### IndexFlatL2（不整理，暴力比较）

```
所有东西堆在一起，每次搜索全部比一遍
类比：100张扑克牌摊在桌上，一张一张翻

优点：100% 准确
缺点：数据多了会慢
适合：< 10万条数据
```

### IndexIVFFlat（先分区，再搜索）

```
IVF = 倒排文件 = 分区

第一步：训练 → 找出每个区域的中心点
第二步：每条数据归到最近的中心（分区）
第三步：搜索时只看相关的区

类比：扑克牌按花色分成4堆，找红桃K直接去红桃堆

优点：快很多
缺点：可能漏掉边界上的数据
适合：10万 ~ 1000万条数据

重要参数：
  nlist  = 分成几个区
  nprobe = 搜索时看几个区（越多越准但越慢）
```

### IndexHNSW（图搜索，跳着找）

```
HNSW = 分层导航小世界 = 多层地图

第3层（最粗略）：只有几个大城市 → 快速跳到大致方向
第2层（稍详细）：更多城市 → 缩小范围
第1层（最详细）：每个社区 → 找到精确位置

类比：找人不是挨家挨户敲门，而是像坐飞机一样"跳着找"

优点：非常快，精度也高
缺点：内存占用大
适合：10万 ~ 1亿条数据
```

### 三种对比

| | FlatL2 | IVFFlat | HNSW |
|---|---|---|---|
| 整理方式 | 不整理 | 分区 | 多层跳转图 |
| 需要训练？ | ❌ | ✅ | ❌ |
| 准确度 | 100% | 可能漏 | 99%+ |
| 速度 | 慢 | 快 | 很快 |
| 内存 | 小 | 中 | 大 |

### 当前选择

学习阶段用 `IndexFlatL2` 就够了，以后记忆库数据量大了再换。

---

## GPU vs CPU：FAISS 的 GPU 加速

### 我的提问

> 我们这里的 faiss，是用 GPU 计算的还是 CPU？我兄弟告诉我，我们要做成 GPU 运算的形式

### CPU vs GPU 性能对比

```
CPU：100万条记忆 → 1-2秒
GPU：100万条记忆 → 0.01秒  ← 快了100倍！
```

GPU 就像有几千个工人同时干活，CPU 只有几个。

### 我的环境

| 项目 | 配置 |
|---|---|
| 显卡 | NVIDIA GeForce RTX 5070 (12GB 显存) |
| 驱动 | CUDA Version 13.0 |
| Python | 3.11 |

### 安装过程中踩的坑

**坑1：没激活环境**
```bash
(base) PS> conda remove faiss-cpu
# 报错！因为 faiss-cpu 装在 ai_project 里，不在 base 里
# 解决：先 conda activate ai_project
```

**坑2：pytorch-cuda=12.4 安装失败**
```bash
conda install -c pytorch faiss-gpu pytorch-cuda=12.4
# 报错！cuda-nvtx 找不到
# 原因：某些 CUDA 组件在 conda 默认渠道里没有
```

**坑3：pip install faiss-gpu-cu12 失败**
```bash
pip install faiss-gpu-cu12
# 报错！Windows 上没有预编译包
```

**最终解决方案：用 conda-forge 渠道**
```bash
conda activate ai_project
conda remove faiss-cpu
conda install -c conda-forge faiss-gpu
```

### 我的提问

> 必须要卸载 CPU 版本吗？安 GPU 的不行吗？

### 回答：必须卸载

```python
# faiss-cpu 和 faiss-gpu 都提供同一个 import faiss
# 两个都装了会冲突

# GPU 版本包含 CPU 的所有功能（超集）
# 就像 A 照能开大车也能开小车，有了 A 照不需要普通驾照
```

### GPU 版本代码改动

只需要多一行代码：

```python
# CPU 版本
index = faiss.IndexFlatL2(d)

# GPU 版本（只多了这一行！）
cpu_index = faiss.IndexFlatL2(d)
gpu_index = faiss.index_cpu_to_all_gpus(cpu_index)  # ← 就这一行
```

### 验证结果

```
FAISS 版本: 1.9.0
GPU 数量: 1
✅ GPU FAISS 可用！
```

---

## 第七课：余弦相似度检索

### L2 距离的问题

```python
# L2 距离同时受"方向"和"长度"影响
# "非常开心" [5.0, 0.0] 和 "有点开心" [1.0, 0.0]
# 虽然方向一样（都是开心），但 L2 距离很远
# 这不合理！
```

### 余弦相似度：只看方向，不看长度

```
 1.0  → 方向完全相同（最像）
 0.0  → 方向垂直（没关系）
-1.0  → 方向完全相反（最不像）
```

### FAISS 实现余弦相似度的方法

```
归一化（向量长度变成1）+ 内积索引（IndexFlatIP）= 余弦相似度
```

### 归一化 = 把向量长度变成1，方向不变

```python
# 向量 [1.0, 1.0, 0.0] 长度 = √2 ≈ 1.414
# 归一化后 → [0.707, 0.707, 0.0] 长度 = 1.0
# 方向没变，只是变短了

faiss.normalize_L2(memories)   # 手动归一化
# 或
model.encode(text, normalize_embeddings=True)  # 模型自动归一化
```

### L2 vs 余弦对比

| | L2 距离 | 余弦相似度 |
|---|---|---|
| 看什么 | 位置距离 | 方向 |
| 值的含义 | 越小越像 | 越大越像 |
| 受长度影响？ | ✅ | ❌ |
| FAISS 索引 | `IndexFlatL2` | `IndexFlatIP` + 归一化 |
| 适合场景 | 数值大小有意义时 | 只关心语义方向时 |

### 项目选择

**用余弦相似度**，因为文本 embedding 我们关心的是"语义方向是否相同"。

---

## 第八课：用真实文本做语义检索

### 核心突破

```
之前：向量是手动编的 [1.0, 0.0, 0.0, 0.0]
现在：向量由 AI 模型自动从中文句子生成！384个数字！
```

### 完整流程

```
中文句子 → SentenceTransformer → 384维向量 → 放进 FAISS → 等待被搜索
```

### SentenceTransformer 模型

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 模型名拆解：
# paraphrase   → 能理解同义句
# multilingual → 支持50+语言（包括中文）
# MiniLM-L12   → 12层小型语言模型
# v2           → 第2版
```

### model.encode() 把文字变成向量

```python
memory_vectors = model.encode(memories, normalize_embeddings=True)
# 输入：8条中文句子
# 输出：8个384维向量
# normalize_embeddings=True → 自动归一化（不用手动调 faiss.normalize_L2）
# shape = (8, 384) → 8行384列
```

### 搜索和取回文字

```python
# FAISS 只存数字，不存文字
# 它返回编号（如 [0, 3, 1]）
# 你需要用编号去原始列表里取文字：
memories[idx]   # 用编号找回原始文字
```

### 实际效果（模型真的理解语义！）

```
查"我今天很开心"   → 找到"打篮球很开心"、"考第一名激动"
查"心情不好"       → 找到"被批评低落"、"吵架难过"
查"关于吃东西的记忆" → 找到"红烧肉好吃"
```

**不是靠关键词匹配，是理解语义！**

---

## 加课：SentenceTransformer 如何把文字变成数字

### 我的提问

> SentenceTransformer 是如何把文字变成数字的，这也太神奇了吧！

### 五步流程

| 步骤 | 做什么 | 类比 |
|---|---|---|
| 1. 分词 | 句子切成小块（子词） | 把字拆成偏旁部首 |
| 2. 查字典 | 每个子词 → 编号 | 给学生编学号 |
| 3. 初始向量 | 每个编号 → 384个数字 | 每个学生写自我介绍卡 |
| 4. Transformer | 词之间互相交流12轮 | 学生们开12轮讨论会 |
| 5. 求平均 | 合并成1个向量 | 写一份全班总结报告 |

### 分词（Tokenization）

```python
# 不是按"字"切，而是按"子词"切
# "今天很开心" → ["今天", "很", "开", "心"]
# "unhappiness" → ["un", "happi", "ness"]

# 世界上词太多，不可能每个都认识
# 但子词碎片数量有限（约3万~5万个）
# 靠碎片就能拼出几乎所有词
```

### 查字典（Vocabulary）

```python
# 每个子词对应一个编号
# "今天" → 2956
# "开心" → 1209
# 字典大约有3万个子词
```

### 初始向量（Embedding Layer）

```python
# 每个编号对应一个384维向量（训练时学会的）
# 意思相近的词，向量也相近：
# "开心" → [0.66, 0.31, 0.82]
# "快乐" → [0.63, 0.29, 0.80]   ← 很接近！
# "难过" → [-0.55, 0.40, -0.71] ← 很不一样！
```

### 求平均（Pooling）

```python
# 每个词都有一个向量
# 全部加起来求平均 → 得到1个向量代表整句话
# 这种方法叫 Mean Pooling
```

### 模型怎么学会的？

```python
# 训练时看了几十亿对句子：
# ("我很开心", "我好快乐") → 标签：相似 → 调整参数让向量接近
# ("我很开心", "我很难过") → 标签：不同 → 调整参数让向量远离
# 重复几十亿次... 模型就学会了
```

---

## 加课：Transformer 的12轮交流到底在干什么

### 我的提问

> Transformer 词之间互相交流12轮，可以具体一点吗？真的好神奇啊！

### 核心机制：注意力（Attention）

每个词都在问一个问题：**"句子里其他词，哪个和我关系最大？"**

### Q、K、V 三件套

| 名称 | 全称 | 含义 | 类比 |
|---|---|---|---|
| Q | Query | 我想找什么？ | 举牌子："我在找运动相关的词" |
| K | Key | 我是什么？ | 胸前名牌："我是一项运动" |
| V | Value | 我有什么信息？ | 手里的资料："篮球的详细信息" |

### 注意力计算过程

以句子 "小明 喜欢 打 篮球" 为例：

**第一步：每个词生成 Q、K、V**
```
"小明": Q="我做了什么？"    K="我是人名"    V="小明的信息"
"喜欢": Q="谁喜欢？喜欢啥？" K="我是动词"    V="喜欢的信息"
"打":   Q="打什么？"        K="我是动作"    V="打的信息"
"篮球": Q="谁打篮球？"      K="我是运动"    V="篮球的信息"
```

**第二步：用 Q 和 K 算注意力分数**
```
              小明的K  喜欢的K  打的K   篮球的K
小明的Q         0.1    0.5     0.3     0.1
喜欢的Q         0.6    0.1     0.1     0.2
打的Q           0.2    0.1     0.1     0.6   ← "打"最关注"篮球"！
篮球的Q         0.1    0.2     0.6     0.1   ← "篮球"最关注"打"！
```

模型自动发现了"打篮球"是一个搭配！

**第三步：用分数加权混合 V**
```
小明的新向量 = 0.1×小明的V + 0.5×喜欢的V + 0.3×打的V + 0.1×篮球的V

结果：小明不再只是一个人名了
它变成了"喜欢打篮球的小明"！
```

### 为什么要12轮？

```
第1轮：每个词知道"直接相关"的词
  "打"知道自己打的是"篮球"

第2轮：间接信息传递过来了
  "小明"通过"喜欢"知道了"打篮球"

第3轮：完整语义理解
  "小明"知道完整含义："小明喜欢打篮球"

...

第12轮：即使很长很复杂的句子，信息也传递完了
```

类比传话游戏：
```
4个人站成一排：小明 — 喜欢 — 打 — 篮球
第1轮：只能和旁边的人说话
第2轮：信息开始向远处传递
第3轮：信息完全贯通
层数越多，能传递越远的信息
```

### "it" 指代的经典例子

```
"The animal didn't cross the street because it was too tired"
问题："it" 指谁？

Transformer 的注意力分数：
  it → animal  注意力最高 (0.40)
  it → street  注意力较低 (0.10)

模型自动理解了 it = animal（动物太累了所以没过马路）
没人教它，它自己从大量文本中学会的！
```

---

## 加课：Transformer 的重点不是计算是架构

### 兄弟原话

> "transformer 的重点不是计算，是架构"

### 理解

```
计算 = 搬砖、和水泥（具体干活）
架构 = 建筑图纸（怎么设计）

Q、K、V 的计算 → 就是矩阵乘法，很基础
注意力分数     → 就是点积，很简单
加权求和       → 小学就会

真正的突破：把这些简单计算用新方式组合
```

### 旧架构 RNN vs 新架构 Transformer

| | RNN | Transformer |
|---|---|---|
| 处理方式 | 排队，一个一个处理 | 开会，所有人同时交流 |
| 速度 | 不能并行，慢 | 可以并行，快 |
| 长距离信息 | 传着传着就忘了 | 任何两个词直接交流 |
| GPU 利用率 | 低 | 高 |

**Transformer 的革命不是发明新数学，而是把简单运算"拼"成了前所未有的架构。**

---

## 第十课：综合实战——迷你版记忆系统

### 这就是兄弟架构的迷你版！

```
用户说话 → 检索相关记忆 → 带着记忆回复 → 把新对话存进记忆 → 循环
```

### 普通 AI vs 有记忆的 AI

```
普通 AI：
  用户："我昨天打篮球了"  AI："好的！"
  用户："我今天好累"      AI："注意休息" ← 不记得昨天打篮球

有记忆的 AI：
  用户："我昨天打篮球了"  AI："好的！" → 存进记忆库
  用户："我今天好累"      AI 检索记忆 → 找到"打篮球"
  AI："是不是昨天打篮球太累了？" ← 记住了！
```

### 完整流程（5步）

| 步骤 | 做了什么 | 对应代码 |
|---|---|---|
| 1. 存记忆 | 文字→向量→放进FAISS | `add_memory()` |
| 2. 检索记忆 | 用户的话→向量→搜索FAISS | `search_memories()` |
| 3. 构建提示词 | 把记忆塞进 system prompt | `chat()` 拼字符串 |
| 4. 调用 AI | 带着记忆让 AI 回复 | `llm_client.chat.completions.create()` |
| 5. 存新记忆 | 这轮对话也存起来 | `add_memory()` |

### 系统需要两个"工具"

```python
# 工具1：embedding_model（文字 → 向量翻译器，负责检索）
embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 工具2：llm_client（大语言模型，负责聊天回复）
llm_client = OpenAI(api_key="你的key", base_url="https://api.deepseek.com")
```

### class 类的基础

```python
# class = 类 = 蓝图/模板
# __init__ = 初始化，创建时自动执行
# self.xxx = 这个对象自己的属性

class MiniMemorySystem:
    def __init__(self):
        self.d = 384                           # 向量维度
        self.index = faiss.IndexFlatIP(self.d)  # FAISS 仓库（空的）
        self.memories = []                      # 文本列表（空的）
```

### add_memory() 方法

```python
def add_memory(self, text):
    vector = embedding_model.encode([text], normalize_embeddings=True)
    vector = np.array(vector, dtype='float32')
    self.index.add(vector)           # 向量存进 FAISS
    self.memories.append(text)       # 文本存进列表
```

**为什么要存两份？**
- FAISS 只存数字（用来搜索）
- memories 列表存文字（用来显示）


```
FAISS 索引（数字）              memories 列表（文字）
0: [0.23, -0.15, ...]          0: "今天打篮球很开心"
1: [-0.31, 0.42, ...]          1: "被老师批评了"
2: [0.18, 0.33, ...]           2: "吃了红烧肉"
```

### search_memories() 方法

```python
def search_memories(self, query, k=3):
    if self.index.ntotal == 0:       # 空仓库直接返回
        return []
    k = min(k, self.index.ntotal)    # 防止 k 比记忆数还大

    # 查询文字 → 向量 → FAISS 搜索
    query_vec = embedding_model.encode([query], normalize_embeddings=True)
    distances, indices = self.index.search(query_vec, k)

    # 过滤：相似度 > 0.3 才保留
    results = []
    for i in range(k):
        if distances[0][i] > 0.3:
            results.append({
                'text': self.memories[indices[0][i]],  # 原始文字
                'score': float(distances[0][i])         # 相似度
            })
    return results
```

**相似度阈值 0.3 的意义：**
- 太高（0.8）→ 太严格，几乎找不到
- 太低（0.1）→ 太宽松，不相关的也混进来
- 0.3 是经验值

### chat() 方法（最核心！）

```python
def chat(self, user_input):
    # 第1步：检索相关记忆
    relevant_memories = self.search_memories(user_input)

    # 第2步：把记忆塞进提示词
    system_prompt = f"""你是一个有记忆能力的AI助手。
    【相关记忆】:
    - 用户昨天打了一下午篮球 (相关度:0.72)
    - 用户最近每天都在运动 (相关度:0.55)
    """

    # 第3步：调用 LLM 生成回复
    response = llm_client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ]
    )
    reply = response.choices[0].message.content

    # 第4步：把这轮对话也存进记忆库
    self.add_memory(f"用户说：{user_input}")
    self.add_memory(f"AI回复：{reply}")

    return reply
```

**这就是"记忆"的魔法所在：**
```
没有记忆 → AI 收到："用户说好累" → 回复通用的"注意休息"
有记忆   → AI 收到："记忆：昨天打篮球。用户说好累" → "是不是打篮球累的？"
```

### 和兄弟架构的对应关系

| 兄弟的架构 | 这个例子 |
|---|---|
| MemoryManager（记忆管理器） | MiniMemorySystem 类 |
| PromptEngine（提示词引擎） | chat() 里构建 system_prompt |
| EmbeddingService（向量服务） | embedding_model.encode() |
| LLM 调用 | llm_client.chat.completions.create() |

---

## 📝 总复习：关键知识点清单

### Python 基础

- [x] `print()` 的 `end` 和 `flush` 参数
- [x] `for` 循环和 `range()`
- [x] `if` 判断（`if content:`）
- [x] f-string 格式化（`f"{value:.4f}"`）
- [x] 列表操作（`append`、索引 `[0]`）
- [x] 字典（`{'text': ..., 'score': ...}`）
- [x] 类 `class`、`__init__`、`self`
- [x] 解包赋值（`distances, indices = ...`）
- [x] `min()` 函数

### API 相关

- [x] `OpenAI()` 创建客户端（api_key + base_url）
- [x] `messages` 列表：system / user / assistant 三种角色
- [x] 非流式：`response.choices[0].message.content`
- [x] 流式：`chunk.choices[0].delta.content`
- [x] `choices` 是列表，默认只有1个元素
- [x] `delta` = 增量（流式），`message` = 完整消息（非流式）
- [x] 多轮对话：每次把历史全部发给 API

### FAISS 向量检索

- [x] 向量 = 一组数字，代表某个东西的特征
- [x] `np.array()` 创建数组，`dtype='float32'`
- [x] `IndexFlatL2` = L2距离索引（越小越像）
- [x] `IndexFlatIP` = 内积索引（越大越像，配合归一化=余弦相似度）
- [x] `index.add()` 添加向量
- [x] `index.search(query, k)` 搜索最近的k个
- [x] 返回 `distances`（距离/相似度）和 `indices`（编号）
- [x] 三种索引：FlatL2（暴力）、IVFFlat（分区）、HNSW（图跳转）
- [x] GPU vs CPU：`faiss.index_cpu_to_all_gpus()` 一行切换

### Embedding 模型

- [x] `SentenceTransformer` 把文字变成384维向量
- [x] `model.encode()` 编码文字
- [x] `normalize_embeddings=True` 自动归一化
- [x] 意思相近的句子 → 向量接近

### Transformer 原理

- [x] 分词 → 查字典 → 初始向量 → 12层注意力交流 → 求平均
- [x] Q（查询）K（键）V（值）三件套
- [x] 注意力分数 = Q和K的匹配程度
- [x] 12轮交流让信息充分传递
- [x] 重点是架构（怎么拼），不是计算（怎么算）

### 记忆系统架构

- [x] 存记忆：文字 → 向量 → FAISS + 原��文本列表
- [x] 检索记忆：查询 → 向量 → FAISS搜索 → 编号 → 取回文字
- [x] 构建提示词：把记忆塞进 system prompt
- [x] 调用 LLM：带着记忆生成回复
- [x] 存新记忆：把对话也存起来，记忆越来越多

---

## 🔗 十节课的学习路线图

```
第一课：基础 API 调用
  └→ 学会调用 AI，发消息收回复

第二课：System / User / Assistant 角色
  └→ 学会控制 AI 的身份和行为

第三课：多轮对话
  └→ 发现问题：历史太长 AI 会"失忆"
  └→ 引出需求：我们需要一个记忆系统！

第四课：流式输出
  └→ 学会让 AI 一个字一个字蹦出来

      ~~~~~ 从这里开始学记忆系统的底层技术 ~~~~~

第六课：FAISS 基础（L2 距离）
  └→ 学会用数字表示记忆，用距离找相似的

第七课：余弦相似度
  └→ 学会更好的相似度计算方法（只看方向）

第八课：真实文本语义检索
  └→ 学会把中文句子变成向量，用 AI 理解语义

      ~~~~~ 把所有技术串起来 ~~~~~

第十课：迷你版记忆系统
  └→ 存记忆→检索→塞提示词→AI回复→存新记忆
  └→ 这就是兄弟架构的简化版！
```

---

## 🔧 环境配置记录

### 最终环境

| 项目 | 版本/配置 |
|---|---|
| 操作系统 | Windows |
| Python | 3.11 |
| 显卡 | NVIDIA RTX 5070 (12GB) |
| CUDA 驱动 | 13.0 |
| FAISS | 1.9.0 GPU 版本 (CUDA 11.8) |
| NumPy | 1.26.4 |
| Conda 环境 | ai_project |
| IDE | PyCharm |
| LLM API | DeepSeek (deepseek-chat) |

### 安装命令记录

```bash
# 创建环境
conda create -n ai_project python=3.11

# 激活环境
conda activate ai_project

# 安装 FAISS GPU 版本
conda install -c conda-forge faiss-gpu

# 安装其他依赖
pip install openai sentence-transformers
```

### 注意事项

1. 操作前必须 `conda activate ai_project`，别在 `base` 环境操作
2. `faiss-cpu` 和 `faiss-gpu` 不能共存，必须先卸载再安装
3. CUDA 驱动向下兼容：驱动13.0可以运行CUDA 11.8/12.x的程序
4. 首次使用 SentenceTransformer 会自动下载模型（约90MB）

---

## 💬 我的提问记录

| 课程 | 我的提问 |
|---|---|
| 第四课 | `print("🤖 ", end="")` 是什么意思？ |
| 加课 | chunk 是什么？那一大坨东西好可怕 |
| 加课 | choices[0] 是干什么的？为什么没看到 choice 数组？ |
| 第六课 | 再仔细讲讲例子6，我还是有点懵逼 |
| 加课 | 创建索引（仓库）这个是干嘛的？ |
| 加课 | IndexFlatL2、IVFFlat、HNSW 是咋整理的？ |
| GPU | FAISS 是用 GPU 还是 CPU？ |
| GPU | 必须要卸载 CPU 版本吗？ |
| GPU | 安装报错了怎么办？（踩了3个坑） |
| 第七课 | 请讲解余弦相似度检索 |
| 第八课 | 请讲解用真实文本做语义检索 |
| 加课 | SentenceTransformer 如何把文字变成数字？太神奇了！ |
| 加课 | Transformer 12轮交流具体在干什么？真的好神奇！ |
| 加课 | 兄弟说"重点不是计算是架构"该如何理解？ |
| 第十课 | 请讲解综合实战迷你版记忆系统 |