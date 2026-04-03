#!/usr/bin/env python3
"""
LangChain RAG Agent for Computer Postgraduate QA
基于LangChain实现的标准化RAG Agent，支持DeepSeek LLM和混合检索
"""

import os
import json
import argparse
import logging
import re
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union
from datetime import datetime
import hashlib
from dotenv import load_dotenv

# 设置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)



from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import JSONLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_classic.chains import RetrievalQA, ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory, ConversationBufferWindowMemory
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from collections import deque

# 本地导入
from config import ConfigManager

class SlidingWindowMemory:
    """滑动窗口记忆，保留最近N轮对话"""

    def __init__(self, window_size: int = 8):
        """
        初始化滑动窗口记忆

        Args:
            window_size: 窗口大小，保留的对话轮数
        """
        self.window_size = window_size
        self.history = deque(maxlen=window_size * 2)  # 每轮包含问题和回答

    def add_interaction(self, question: str, answer: str) -> None:
        """添加一轮对话交互"""
        self.history.append(("user", question))
        self.history.append(("assistant", answer))

    def get_history(self) -> List[Tuple[str, str]]:
        """获取对话历史"""
        return list(self.history)

    def get_formatted_history(self, as_string: bool = False) -> Union[str, List[str]]:
        """获取格式化的对话历史"""
        formatted = []
        for i in range(0, len(self.history), 2):
            if i + 1 < len(self.history):
                role_q, question = self.history[i]
                role_a, answer = self.history[i + 1]
                formatted.append(f"用户: {question}")
                formatted.append(f"助手: {answer}")

        if as_string:
            return "\n".join(formatted)
        return formatted

    def clear(self) -> None:
        """清空对话历史"""
        self.history.clear()

    def count_turns(self) -> int:
        """返回当前对话轮数"""
        return len(self.history) // 2


class LangChainRAGAgent:
    """基于LangChain的RAG Agent"""

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化RAG Agent

        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.get_all_configs()

        # 初始化组件
        self.embedding_model = None
        self.vector_store = None
        self.retriever = None
        self.llm = None
        self.qa_chain = None
        self.memory = SlidingWindowMemory(window_size=8)  # 滑动窗口记忆，保留最近8轮对话

        logger.info("LangChain RAG Agent初始化开始")

    def is_cs_postgraduate_question(self, question: str) -> bool:
        """
        判断问题是否属于计算机考研领域。
        先使用关键词规则快速判断，边界情况再用LLM二分类。
        """
        text = (question or "").strip().lower()
        if not text:
            return False

        cs_keywords = [
            "408", "考研", "计算机", "数据结构", "操作系统", "组成原理", "计组",
            "计算机网络", "网络层", "传输层", "tcp", "udp", "数据库", "sql",
            "算法", "复杂度", "进程", "线程", "死锁", "虚拟内存", "分页",
            "中断", "指令", "cpu", "缓存", "编译原理", "离散数学", "线性代数",
            "概率论", "真题", "复试", "初试", "择校", "调剂"
        ]
        non_cs_keywords = [
            "天气", "温度", "下雨", "股价", "股票", "基金", "彩票", "星座", "塔罗",
            "电影", "电视剧", "综艺", "明星", "八卦", "体育", "足球", "篮球",
            "旅游", "酒店", "机票", "美食", "菜谱", "减肥", "穿搭", "化妆",
            "恋爱", "情感", "宠物", "笑话", "今天几号", "几点", "新闻"
        ]

        if any(k in text for k in non_cs_keywords) and not any(k in text for k in cs_keywords):
            return False
        if any(k in text for k in cs_keywords):
            return True

        # 仅保留中英文、数字和常见符号，降低噪声
        cleaned = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff\s\?\？\.\,，。]", "", text)
        if len(cleaned) <= 6:
            return False

        # 边界问题交给LLM做严格二分类（只输出YES/NO）
        try:
            if self.llm is None:
                return False
            classify_prompt = (
                "你是分类器。判断用户问题是否属于“计算机考研（尤其408）”相关。\n"
                "如果属于，输出 YES；如果不属于，输出 NO。\n"
                "只输出 YES 或 NO，不要输出其他内容。\n\n"
                f"用户问题：{question}"
            )
            cls_resp = self.llm.invoke(classify_prompt)
            cls_text = (getattr(cls_resp, "content", "") or str(cls_resp)).strip().upper()
            return cls_text.startswith("YES")
        except Exception as e:
            logger.warning(f"领域分类失败，默认拒答: {e}")
            return False

    def load_documents(self, json_path: str) -> List[Document]:
        """
        从JSON文件加载文档

        Args:
            json_path: JSON文件路径

        Returns:
            文档列表
        """
        logger.info(f"从 {json_path} 加载文档")

        # 使用JSONLoader加载文档
        def metadata_func(record: dict, metadata: dict) -> dict:
            """提取元数据"""
            if "metadata" in record:
                metadata.update(record["metadata"])
            metadata["id"] = record.get("id", "")
            metadata["token_count"] = record.get("token_count", 0)
            return metadata

        loader = JSONLoader(
            file_path=json_path,
            jq_schema=".documents[]",
            content_key="content",
            metadata_func=metadata_func
        )

        documents = loader.load()
        logger.info(f"加载了 {len(documents)} 个文档")
        return documents

    def load_raw_documents(self, raw_docs_dir: str) -> List[Document]:
        """
        从原始文本目录加载文档（.md/.txt）

        Args:
            raw_docs_dir: 原始文档目录

        Returns:
            文档列表
        """
        raw_path = Path(raw_docs_dir)
        if not raw_path.exists():
            raise FileNotFoundError(f"原始文档目录不存在: {raw_docs_dir}")

        file_paths = sorted(list(raw_path.glob("*.md")) + list(raw_path.glob("*.txt")))
        if not file_paths:
            raise FileNotFoundError(f"原始文档目录中没有 .md/.txt 文件: {raw_docs_dir}")

        documents: List[Document] = []
        for file_path in file_paths:
            content = file_path.read_text(encoding="utf-8")
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "id": file_path.stem,
                        "source": str(file_path),
                        "file_name": file_path.name
                    }
                )
            )

        logger.info(f"从原始目录加载了 {len(documents)} 个文档")
        return documents

    def split_documents(self, documents: List[Document],
                       chunk_size: int = 200,
                       chunk_overlap: int = 20) -> List[Document]:
        """
        分割文档为小块

        Args:
            documents: 文档列表
            chunk_size: 块大小
            chunk_overlap: 重叠大小

        Returns:
            分割后的文档列表
        """
        logger.info(f"分割文档，块大小={chunk_size}, 重叠={chunk_overlap}")

        # 中文友好的分割器
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
            length_function=len,
            is_separator_regex=False
        )

        split_docs = text_splitter.split_documents(documents)
        logger.info(f"文档分割完成，共 {len(split_docs)} 个块")
        return split_docs

    def init_embedding_model(self) -> HuggingFaceEmbeddings:
        """
        初始化嵌入模型

        Returns:
            嵌入模型实例
        """
        model_name = self.config["model"]["embedding_model"]
        logger.info(f"初始化嵌入模型: {model_name}")

        embeddings = HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        return embeddings

    def create_vector_store(self, documents: List[Document],
                          embeddings: HuggingFaceEmbeddings,
                          save_path: Optional[str] = None) -> FAISS:
        """
        创建向量存储

        Args:
            documents: 文档列表
            embeddings: 嵌入模型
            save_path: 保存路径

        Returns:
            FAISS向量存储
        """
        logger.info("创建FAISS向量存储")

        # 创建向量存储
        vector_store = FAISS.from_documents(documents, embeddings)

        # 保存向量存储
        if save_path:
            save_dir = Path(save_path)
            save_dir.mkdir(parents=True, exist_ok=True)
            vector_store.save_local(save_path)
            logger.info(f"向量存储保存到: {save_path}")

        return vector_store

    def load_vector_store(self, load_path: str,
                         embeddings: HuggingFaceEmbeddings) -> FAISS:
        """
        加载向量存储

        Args:
            load_path: 加载路径
            embeddings: 嵌入模型

        Returns:
            FAISS向量存储
        """
        logger.info(f"从 {load_path} 加载向量存储")

        if not Path(load_path).exists():
            raise FileNotFoundError(f"向量存储路径不存在: {load_path}")

        vector_store = FAISS.load_local(load_path, embeddings, allow_dangerous_deserialization=True)
        logger.info(f"向量存储加载完成，包含 {vector_store.index.ntotal} 个向量")
        return vector_store

    def init_llm(self):
        """
        初始化LLM

        Returns:
            LLM实例
        """

        model_config = self.config["model"]
        provider = model_config.get("llm_provider", "deepseek")
        model_name = model_config.get("llm_model", "deepseek-chat")
        api_key = model_config.get("llm_api_key") or os.getenv("DEEPSEEK_API_KEY")
        base_url = model_config.get("llm_base_url") or "https://api.deepseek.com"

        logger.info(f"初始化LLM: {provider}/{model_name}")

        if provider == "deepseek":
            # 使用OpenAI兼容接口
            llm = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url,
                temperature=model_config.get("llm_temperature", 0.3),
                max_tokens=model_config.get("llm_max_tokens", 2000),
                timeout=30
            )
        elif provider == "openai":
            llm = ChatOpenAI(
                model=model_name,
                api_key=api_key,
                base_url=base_url or "https://api.openai.com/v1",
                temperature=model_config.get("llm_temperature", 0.3),
                max_tokens=model_config.get("llm_max_tokens", 2000)
            )
        else:
            raise ValueError(f"不支持的LLM提供者: {provider}")

        return llm

    def create_retriever(self, vector_store: FAISS,
                        search_type: str = "similarity",
                        search_kwargs: Optional[Dict] = None) -> Any:
        """
        创建检索器

        Args:
            vector_store: 向量存储
            search_type: 搜索类型
            search_kwargs: 搜索参数

        Returns:
            检索器
        """
        if search_kwargs is None:
            search_kwargs = {"k": 10}

        retriever = vector_store.as_retriever(
            search_type=search_type,
            search_kwargs=search_kwargs
        )

        return retriever

    def create_qa_chain(self, retriever: Any, llm: Any,
                       chain_type: str = "stuff",
                       memory: bool = True) -> Any:
        """
        创建问答链

        Args:
            retriever: 检索器
            llm: LLM实例
            chain_type: 链类型
            memory: 是否使用记忆（默认True，使用滑动窗口记忆）

        Returns:
            问答链
        """
        logger.info(f"创建问答链，类型={chain_type}, 记忆={memory}")

        # 加载提示模板
        def load_prompt_template(file_path: str, fallback_template: str, template_name: str) -> str:
            """从文件加载提示模板，不存在时使用回退模板"""
            path = Path(file_path)
            if path.exists():
                return path.read_text(encoding="utf-8")
            else:
                logger.warning(f"{template_name}文件不存在: {file_path}，使用内置回退模板")
                return fallback_template

        # 加载回答提示模板
        answer_template_path = self.config["generation"]["prompt_template_path"]
        answer_fallback_template = """你是一个考研智能问答助手，请根据以下检索到的资料和对话历史回答问题。

对话历史：
{chat_history}

检索到的相关资料：
{context}

用户问题：{question}

请根据以上信息回答问题，如果资料中没有相关信息，请如实说明。"""
        answer_template = load_prompt_template(
            answer_template_path,
            answer_fallback_template,
            "回答提示模板"
        )

        # 加载问题改写提示模板
        rewrite_template_path = "./prompts/question_rewrite_prompt.txt"
        rewrite_fallback_template = """请根据以下对话历史将当前问题改写成完整、明确的问题。

对话历史：
{chat_history}

当前问题：{question}

改写后的问题："""
        rewrite_template = load_prompt_template(
            rewrite_template_path,
            rewrite_fallback_template,
            "问题改写提示模板"
        )

        # 创建回答提示模板
        answer_prompt = PromptTemplate(
            template=answer_template,
            input_variables=["context", "question", "chat_history"]
        )

        # 创建问题改写提示模板（用于ConversationalRetrievalChain的condense_question_prompt）
        condense_question_prompt = PromptTemplate(
            template=rewrite_template,
            input_variables=["chat_history", "question"]
        )

        chain_type_kwargs = {"prompt": answer_prompt}

        if memory:
            # 使用滑动窗口记忆（保留最近8轮对话）
            memory_obj = ConversationBufferWindowMemory(
                memory_key="chat_history",
                k=16,  # 保留最近16条消息（8轮对话，每轮包含用户问题和助手回答）
                return_messages=True,
                output_key="answer"
            )

            qa_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=retriever,
                memory=memory_obj,
                chain_type=chain_type,
                combine_docs_chain_kwargs=chain_type_kwargs,
                condense_question_prompt=condense_question_prompt,
                return_source_documents=True,
                verbose=False
            )
        else:
            # 简单的RetrievalQA（无记忆）
            qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type=chain_type,
                retriever=retriever,
                chain_type_kwargs=chain_type_kwargs,
                return_source_documents=True
            )

        return qa_chain

    def initialize(self,
                  data_path: Optional[str] = None,
                  vector_store_path: Optional[str] = None,
                  rebuild_index: bool = False):
        """
        初始化RAG Agent

        Args:
            data_path: 原始文档目录路径（默认使用 ./data/raw_docs）
            vector_store_path: 向量存储路径
            rebuild_index: 是否重建索引
        """
        logger.info("开始初始化RAG Agent")

        # 1. 初始化嵌入模型
        self.embedding_model = self.init_embedding_model()

        # 2. 加载或创建向量存储
        effective_vector_store_path = vector_store_path or self.config["system"]["indices_dir"] + "/faiss_index"
        if not rebuild_index and Path(effective_vector_store_path).exists():
            # 加载现有向量存储
            self.vector_store = self.load_vector_store(effective_vector_store_path, self.embedding_model)
        else:
            # 直接从原始文本目录构建索引
            raw_docs_dir = data_path or self.config["system"]["raw_docs_dir"]
            logger.info(f"从原始文本目录加载文档: {raw_docs_dir}")
            documents = self.load_raw_documents(raw_docs_dir)

            # 分割文档
            split_docs = self.split_documents(documents)

            # 创建向量存储（默认保存在项目 data/indices/faiss_index）
            self.vector_store = self.create_vector_store(split_docs, self.embedding_model, effective_vector_store_path)

        # 3. 创建检索器
        search_kwargs = {
            "k": self.config["retrieval"]["final_retrieval_k"],
            "score_threshold": self.config["retrieval"]["similarity_threshold"]
        }
        self.retriever = self.create_retriever(
            self.vector_store,
            search_type="similarity_score_threshold",
            search_kwargs=search_kwargs
        )

        # 4. 初始化LLM
        self.llm = self.init_llm()

        # 5. 创建问答链（启用滑动窗口记忆）
        self.qa_chain = self.create_qa_chain(
            self.retriever,
            self.llm,
            chain_type="stuff",
            memory=True
        )

        logger.info("RAG Agent初始化完成")

    def query(self, question: str, chat_history: Optional[List] = None) -> Dict[str, Any]:
        """
        查询RAG Agent

        Args:
            question: 用户问题
            chat_history: 对话历史

        Returns:
            响应字典
        """
        logger.info(f"处理问题: {question}")

        start_time = datetime.now()

        # 领域前置拦截：非计算机考研问题直接拒答，不进入检索和生成
        if not self.is_cs_postgraduate_question(question):
            response_time = (datetime.now() - start_time).total_seconds()
            reject_answer = "这个问题不属于计算机考研范畴，请您重新提问。"
            logger.info("问题被领域拦截，已拒答")
            return {
                "question": question,
                "answer": reject_answer,
                "sources": [],
                "confidence": 1.0,
                "response_time": response_time,
                "timestamp": datetime.now().isoformat(),
                "chat_history": self.memory.get_formatted_history(as_string=True),
                "turns": self.memory.count_turns()
            }

        try:
            # 执行查询（尝试不同输入键以适应不同链类型）
            try:
                # ConversationalRetrievalChain 通常使用 "question" 作为输入键
                result = self.qa_chain({"question": question})
            except (KeyError, TypeError):
                # 否则尝试 "query" 键（RetrievalQA）
                result = self.qa_chain({"query": question})

            # 提取结果
            answer = result.get("result", "")
            if not answer:
                answer = result.get("answer", "")

            source_docs = result.get("source_documents", [])

            # 处理源文档信息
            sources = []
            for i, doc in enumerate(source_docs):
                source_info = {
                    "id": doc.metadata.get("id", f"doc_{i}"),
                    "content_preview": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                    "metadata": doc.metadata,
                    "relevance_score": 1.0 - (i * 0.1)  # 简单估算
                }
                sources.append(source_info)

            # 更新自定义滑动窗口记忆
            if answer:
                self.memory.add_interaction(question, answer)

            # 计算置信度（基于源文档数量和内容）
            confidence = min(0.3 + len(source_docs) * 0.1, 0.95) if source_docs else 0.3

            response_time = (datetime.now() - start_time).total_seconds()

            # 获取当前对话历史（格式化）
            formatted_history = self.memory.get_formatted_history(as_string=True)

            response = {
                "question": question,
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
                "response_time": response_time,
                "timestamp": datetime.now().isoformat(),
                "chat_history": formatted_history,
                "turns": self.memory.count_turns()
            }

            logger.info(f"查询完成，置信度: {confidence:.2%}, 耗时: {response_time:.2f}秒, 对话轮数: {self.memory.count_turns()}")
            return response

        except Exception as e:
            logger.error(f"查询失败: {e}")
            raise

    def interactive_mode(self):
        """交互模式"""
        print("\n" + "="*60)
        print("LangChain RAG Agent - 交互模式")
        print("基于DeepSeek和FAISS的计算机考研问答系统")
        print("滑动窗口记忆（最近8轮对话）已启用")
        print("可用命令:")
        print("  /history - 显示对话历史")
        print("  /clear   - 清空对话记忆")
        print("  /turns   - 显示当前对话轮数")
        print("  quit/exit/退出 - 退出程序")
        print("="*60)

        while True:
            try:
                question = input("\n请输入问题: ").strip()

                # 处理特殊命令
                if question.lower() in ['quit', 'exit', '退出']:
                    print("再见!")
                    break
                elif question.lower() in ['/history', '/历史']:
                    history = self.memory.get_formatted_history(as_string=True)
                    if history:
                        print("\n对话历史:")
                        print("="*40)
                        print(history)
                    else:
                        print("对话历史为空")
                    continue
                elif question.lower() in ['/clear', '/清空']:
                    self.memory.clear()
                    # 同时清空链的内部记忆（如果存在）
                    if hasattr(self.qa_chain, 'memory') and self.qa_chain.memory:
                        self.qa_chain.memory.clear()
                    print("对话记忆已清空")
                    continue
                elif question.lower() in ['/turns', '/轮数']:
                    turns = self.memory.count_turns()
                    print(f"当前对话轮数: {turns} (最多保留8轮)")
                    continue

                if not question:
                    continue

                # 处理问题
                response = self.query(question)

                # 显示结果
                print("\n" + "="*40)
                print("答案:")
                print("="*40)
                print(f"\n{response['answer']}")

                if response['sources']:
                    print(f"\n参考资料 ({len(response['sources'])} 个):")
                    for i, source in enumerate(response['sources']):
                        print(f"\n[{i+1}] {source['content_preview']}")
                        if 'metadata' in source and source['metadata'].get('source'):
                            print(f"   来源: {source['metadata']['source']}")

                print(f"\n置信度: {response['confidence']:.2%}")
                print(f"响应时间: {response['response_time']:.2f}秒")
                print(f"对话轮数: {response['turns']}/8")

            except KeyboardInterrupt:
                print("\n\n程序被中断")
                break
            except Exception as e:
                print(f"处理问题时出错: {e}")

def main():
    """主函数"""


    load_dotenv()
    parser = argparse.ArgumentParser(description="LangChain RAG Agent")
    parser.add_argument("--data-path", "-d", help="数据文件路径")
    parser.add_argument("--vector-store", "-v", help="向量存储路径")
    parser.add_argument("--rebuild", "-r", action="store_true", help="重建索引")
    parser.add_argument("--question", "-q", help="直接提问")
    parser.add_argument("--interactive", "-i", action="store_true", help="交互模式")
    parser.add_argument("--config", "-c", help="配置文件路径")

    args = parser.parse_args()

    try:
        # 初始化Agent
        agent = LangChainRAGAgent(args.config)

        # 初始化组件
        agent.initialize(
            data_path=args.data_path,
            vector_store_path=args.vector_store,
            rebuild_index=args.rebuild
        )

        # 交互模式
        if args.interactive:
            agent.interactive_mode()

        # 直接提问
        elif args.question:
            response = agent.query(args.question)
            print(json.dumps(response, ensure_ascii=False, indent=2))

        else:
            print("请提供问题或使用交互模式")
            print("示例:")
            print("  python langchain_rag_agent.py --question '什么是虚拟内存？'")
            print("  python langchain_rag_agent.py --interactive")
            print("  python langchain_rag_agent.py --rebuild --data-path ./data/processed/processed_computer_docs.json")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()