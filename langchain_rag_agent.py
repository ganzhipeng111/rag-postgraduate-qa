#!/usr/bin/env python3
"""
LangChain RAG Agent for Computer Postgraduate QA
基于LangChain实现的标准化RAG Agent，支持DeepSeek LLM和混合检索
"""

import os
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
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
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

# 本地导入
from config import ConfigManager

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

        logger.info("LangChain RAG Agent初始化开始")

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
                       memory: bool = False) -> Any:
        """
        创建问答链

        Args:
            retriever: 检索器
            llm: LLM实例
            chain_type: 链类型
            memory: 是否使用记忆

        Returns:
            问答链
        """
        logger.info(f"创建问答链，类型={chain_type}, 记忆={memory}")

        # 中文提示模板
        prompt_template = """你是一个专业的计算机考研问答助手，请根据以下上下文信息回答用户的问题。
        上下文信息可能包含多个相关文档，请仔细阅读并综合这些信息来回答问题。
        当用户提问与计算机考研无关的问题时，请回答“这个问题不属于计算机考研范畴，请您重新提问。”

        上下文信息:
        {context}

        用户问题: {question}

        请按照以下要求生成答案:
        1. 基于上下文信息准确回答问题，不要编造上下文之外的信息
        2. 如果上下文信息不足，请如实说明并给出获取更多信息的建议
        3. 对于计算机专业问题，提供清晰、准确、专业的解释
        4. 对于代码相关的问题，提供可运行的代码示例
        5. 对于概念性问题，提供定义、特点、应用场景
        6. 对于比较类问题，提供对比分析
        7. 在答案末尾注明引用的文档编号

        请生成专业、准确、有用的答案:"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        chain_type_kwargs = {"prompt": PROMPT}

        if memory:
            # 使用对话记忆
            memory_obj = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer"
            )

            qa_chain = ConversationalRetrievalChain.from_llm(
                llm=llm,
                retriever=retriever,
                memory=memory_obj,
                chain_type=chain_type,
                chain_type_kwargs=chain_type_kwargs,
                return_source_documents=True,
                verbose=True
            )
        else:
            # 简单的RetrievalQA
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

        # 5. 创建问答链
        self.qa_chain = self.create_qa_chain(
            self.retriever,
            self.llm,
            chain_type="stuff",
            memory=False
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

        try:
            # 执行查询
            result = self.qa_chain({"query": question})

            # 提取结果
            answer = result.get("result", "")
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

            # 计算置信度（基于源文档数量和内容）
            confidence = min(0.3 + len(source_docs) * 0.1, 0.95) if source_docs else 0.3

            response_time = (datetime.now() - start_time).total_seconds()

            response = {
                "question": question,
                "answer": answer,
                "sources": sources,
                "confidence": confidence,
                "response_time": response_time,
                "timestamp": datetime.now().isoformat()
            }

            logger.info(f"查询完成，置信度: {confidence:.2%}, 耗时: {response_time:.2f}秒")
            return response

        except Exception as e:
            logger.error(f"查询失败: {e}")
            raise

    def interactive_mode(self):
        """交互模式"""
        print("\n" + "="*60)
        print("LangChain RAG Agent - 交互模式")
        print("基于DeepSeek和FAISS的计算机考研问答系统")
        print("输入 'quit' 或 'exit' 退出")
        print("="*60)

        while True:
            try:
                question = input("\n请输入问题: ").strip()

                if question.lower() in ['quit', 'exit', '退出']:
                    print("再见!")
                    break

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