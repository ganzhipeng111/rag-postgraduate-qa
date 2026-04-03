#!/usr/bin/env python3
"""
RAG问答系统配置管理
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class ModelConfig:
    """模型配置"""
    # 嵌入模型
    embedding_model: str = "BAAI/bge-small-zh-v1.5"
    embedding_dimension: int = 768

    # LLM配置
    llm_provider: str = "deepseek"  # deepseek, openai, local
    llm_model: str = "deepseek-chat"
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None
    llm_temperature: float = 0.3
    llm_max_tokens: int = 2000

    # 本地模型路径（如果使用本地模型）
    local_model_path: Optional[str] = None

@dataclass
class RetrievalConfig:
    """检索配置"""
    # 混合检索参数
    faiss_index_type: str = "FlatIP"
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    # RRF配置
    rrf_k: int = 60

    # 检索数量
    initial_retrieval_k: int = 50  # 初始检索数量
    final_retrieval_k: int = 10    # 最终返回数量

    # 相似度阈值
    similarity_threshold: float = 0.3

    # 元数据过滤权重
    metadata_weights: dict = None

    def __post_init__(self):
        if self.metadata_weights is None:
            self.metadata_weights = {
                "difficulty": 0.3,
                "subject": 0.4,
                "year": 0.2,
                "source_authority": 0.1
            }

@dataclass
class GenerationConfig:
    """生成配置"""
    # 上下文管理
    max_context_tokens: int = 4000
    max_answer_tokens: int = 1000

    # 提示模板
    prompt_template_path: str = "./prompts/default_prompt.txt"

    # 幻觉减少
    enable_fact_checking: bool = True
    min_confidence_threshold: float = 0.6

    # 答案格式
    require_citations: bool = True
    answer_format: str = "structured"  # structured, freeform

@dataclass
class SystemConfig:
    """系统配置"""
    # 路径配置
    data_dir: str = "./data"
    raw_docs_dir: str = "./data/raw_docs"
    processed_docs_dir: str = "./data/processed"
    indices_dir: str = "./data/indices"
    cache_dir: str = "./data/cache"

    # 日志配置
    log_level: str = "INFO"
    log_file: str = "./logs/rag_system.log"

    # 性能配置
    enable_caching: bool = True
    cache_ttl: int = 3600  # 缓存过期时间（秒）

    # API配置
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4

class ConfigManager:
    """配置管理器"""

    def __init__(self, config_file: Optional[str] = None):
        self.config_file = config_file
        self.model_config = ModelConfig()
        self.retrieval_config = RetrievalConfig()
        self.generation_config = GenerationConfig()
        self.system_config = SystemConfig()

        # 从环境变量加载
        self._load_from_env()

        # 从配置文件加载（如果提供）
        if config_file and Path(config_file).exists():
            self._load_from_file(config_file)

    def _load_from_env(self):
        """从环境变量加载配置"""
        # 模型配置
        if os.getenv("EMBEDDING_MODEL"):
            self.model_config.embedding_model = os.getenv("EMBEDDING_MODEL")

        if os.getenv("LLM_PROVIDER"):
            self.model_config.llm_provider = os.getenv("LLM_PROVIDER")

        if os.getenv("LLM_MODEL"):
            self.model_config.llm_model = os.getenv("LLM_MODEL")

        if os.getenv("LLM_API_KEY"):
            self.model_config.llm_api_key = os.getenv("LLM_API_KEY")

        if os.getenv("LLM_BASE_URL"):
            self.model_config.llm_base_url = os.getenv("LLM_BASE_URL")

        # 系统配置
        if os.getenv("DATA_DIR"):
            self.system_config.data_dir = os.getenv("DATA_DIR")
            self.system_config.raw_docs_dir = f"{self.system_config.data_dir}/raw_docs"
            self.system_config.processed_docs_dir = f"{self.system_config.data_dir}/processed"
            self.system_config.indices_dir = f"{self.system_config.data_dir}/indices"
            self.system_config.cache_dir = f"{self.system_config.data_dir}/cache"

    def _load_from_file(self, config_file: str):
        """从配置文件加载"""
        # 这里可以添加JSON/YAML配置文件支持
        pass

    def validate(self) -> bool:
        """验证配置"""
        # 检查必要的目录
        directories = [
            self.system_config.data_dir,
            self.system_config.raw_docs_dir,
            self.system_config.processed_docs_dir,
            self.system_config.indices_dir,
            self.system_config.cache_dir
        ]

        for dir_path in directories:
            Path(dir_path).mkdir(parents=True, exist_ok=True)

        # 检查必要的配置
        if self.model_config.llm_provider == "deepseek":
            if not self.model_config.llm_api_key:
                raise ValueError("DeepSeek API key is required")

        return True

    def get_all_configs(self) -> dict:
        """获取所有配置"""
        return {
            "model": self.model_config.__dict__,
            "retrieval": self.retrieval_config.__dict__,
            "generation": self.generation_config.__dict__,
            "system": self.system_config.__dict__
        }

# 默认配置实例
default_config = ConfigManager()