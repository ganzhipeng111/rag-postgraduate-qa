# LangChain RAG Agent for Computer Postgraduate QA

一个基于 LangChain + FAISS + DeepSeek LLM 的检索增强生成（RAG）系统，专为计算机考研问答设计。

## 功能特性

- **原始文本直接处理**：无需预处理，直接读取 `.md/.txt` 文档
- **智能文档切分**：支持中文友好的递归分割（按段落、句子、标点符号）
- **高效向量检索**：基于 FAISS 的相似度搜索，毫秒级响应
- **LLM 问答链**：集成 DeepSeek/OpenAI 等 LLM，生成准确答案
- **领域问题拦截**：非计算机考研问题会在检索前被识别并礼貌拒答
- **多轮对话记忆**：默认启用滑动窗口记忆，保留最近 8 轮对话上下文
- **可配置提示词**：回答与问题改写模板支持通过 `prompts/*.txt` 独立维护
- **索引持久化**：自动保存向量索引，支持增量更新
- **交互式界面**：命令行交互模式，支持批量提问

## 快速开始

### 1. 环境要求

- Python 3.8+
- 依赖包见 `requirements.txt`

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置 API Key

编辑 `.env` 文件，设置你的 LLM API Key：

```env
# DeepSeek API 配置
DEEPSEEK_API_KEY=sk-your-api-key-here
LLM_PROVIDER=deepseek

# 系统配置
DATA_DIR=./data
LOG_LEVEL=INFO
```

> **注意**：不要将真实 API Key 提交到版本控制。建议使用 `.env.example` 作为模板。

### 4. 准备文档

将你的原始文档（`.md` 或 `.txt`）放在 `data/raw_docs/` 目录下：

```
data/raw_docs/
├── computer-postgraduate-408.md
└── postgraduate-knowledge-base.md
```

### 5. 运行系统

**交互模式**（首次会自动构建索引）：

```bash
python langchain_rag_agent.py --interactive
```

**直接提问**：

```bash
python langchain_rag_agent.py --question "什么是虚拟内存？"
```

**强制重建索引**（修改文档或参数后）：

```bash
python langchain_rag_agent.py --rebuild --interactive
```

## 使用示例

### 交互模式

```
LangChain RAG Agent - 交互模式
基于DeepSeek和FAISS的计算机考研问答系统
输入 'quit' 或 'exit' 退出
============================================================

请输入问题: 什么是虚拟内存？

============================================================
答案:
============================================================

虚拟内存是计算机系统中的一种内存管理技术...

参考资料 (3 个):

[1] 虚拟内存是一种内存管理技术，允许程序使用比物理内存更大的地址空间...
   来源: data/raw_docs/computer-postgraduate-408.md

置信度: 60.00%
响应时间: 2.34秒
```

### 命令行参数

```bash
python langchain_rag_agent.py --help

optional arguments:
  -h, --help            show this help message and exit
  --data-path DATA_PATH, -d DATA_PATH
                        原始文档目录路径（默认 ./data/raw_docs）
  --vector-store VECTOR_STORE, -v VECTOR_STORE
                        向量存储路径（默认 ./data/indices/faiss_index）
  --rebuild, -r         强制重建索引
  --question QUESTION, -q QUESTION
                        直接提问（非交互模式）
  --interactive, -i     交互模式
  --config CONFIG, -c CONFIG
                        配置文件路径
```

## 项目结构

```
rag-postgraduate-qa/
├── langchain_rag_agent.py      # 核心 RAG Agent 实现
├── config.py                   # 配置管理
├── requirements.txt            # 依赖列表
├── .env                        # 环境变量
├── README.md                   # 本文档
├── prompts/
│   ├── answer_prompt.txt       # 回答模板
│   └── question_rewrite_prompt.txt  # 多轮对话问题改写模板
├── data/
│   ├── raw_docs/              # 原始文档目录
│   │   ├── computer-postgraduate-408.md
│   │   └── postgraduate-knowledge-base.md
│   ├── processed/             # 处理后的文档（可选）
│   └── indices/               # 向量索引存储
│       └── faiss_index/
│           ├── index.faiss    # FAISS 向量索引
│           └── index.pkl      # 文档元数据
└── logs/                      # 日志文件
```

## 核心参数调优

编辑 `langchain_rag_agent.py` 中的 `split_documents()` 方法调整文档切分参数：

```python
def split_documents(self, documents: List[Document],
                   chunk_size: int = 200,        # 块大小（字符数）
                   chunk_overlap: int = 20) -> List[Document]:  # 重叠大小
```

- **chunk_size**：越小检索粒度越细，但索引更大；越大上下文更完整，但可能丢失细节
- **chunk_overlap**：重叠部分确保上下文连贯性，通常设为 chunk_size 的 10%

修改后需要重建索引：

```bash
python langchain_rag_agent.py --rebuild
```

## 配置说明

### 模型配置（`config.py`）

```python
# 嵌入模型
embedding_model: str = "BAAI/bge-small-zh-v1.5"  # 中文向量模型

# LLM 配置
llm_provider: str = "deepseek"                    # LLM 提供商
llm_model: str = "deepseek-chat"                  # 模型名称
llm_temperature: float = 0.3                      # 生成多样性（0-1）
llm_max_tokens: int = 2000                        # 最大输出长度
```

### 检索配置

```python
final_retrieval_k: int = 10                       # 返回文档数
similarity_threshold: float = 0.3                 # 相似度阈值
```

### 生成与提示词配置

```python
# 回答模板文件路径（默认）
prompt_template_path: str = "./prompts/answer_prompt.txt"
```

- `prompts/answer_prompt.txt`：用于最终回答生成
- `prompts/question_rewrite_prompt.txt`：用于多轮对话时的问题改写（将追问改写为完整问题）
- 若模板文件不存在，系统会回退到内置模板并输出告警日志

## 工作流程

```
原始文档 (.md/.txt)
    ↓
加载文档 (load_raw_documents)
    ↓
文档切分 (split_documents) → 200 字符/块，20 字符重叠
    ↓
向量化 (HuggingFaceEmbeddings) → BAAI/bge-small-zh-v1.5
    ↓
构建索引 (FAISS) → 保存到 data/indices/faiss_index
    ↓
用户提问
    ↓
领域问题判断（非计算机考研问题直接拒答）
    ↓
问题改写（多轮对话时）
    ↓
检索相关文档 (similarity_score_threshold)
    ↓
LLM 生成答案 (DeepSeek/OpenAI)
    ↓
返回答案 + 置信度 + 参考资料
```

## 常见问题

**Q: 首次运行很慢，为什么？**  
A: 首次需要下载嵌入模型（~400MB）和构建索引。后续启动会直接加载已保存的索引，速度会快很多。

**Q: 如何更换 LLM？**  
A: 修改 `.env` 中的 `LLM_PROVIDER` 和 `DEEPSEEK_API_KEY`，或在 `config.py` 中配置其他 LLM 提供商。

**Q: 置信度是如何计算的？**  
A: 当前基于检索到的文档数量启发式计算。可在 `query()` 方法中自定义更复杂的评分逻辑。

**Q: 支持哪些文档格式？**  
A: 目前支持 `.md` 和 `.txt`。可扩展支持 `.pdf`、`.docx` 等格式。

## 贡献指南

欢迎提交 Issue 和 Pull Request！

## 许可证

MIT License

## 致谢

- [LangChain](https://github.com/langchain-ai/langchain)
- [FAISS](https://github.com/facebookresearch/faiss)
- [DeepSeek](https://www.deepseek.com/)
- [Hugging Face](https://huggingface.co/)
