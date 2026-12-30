# 实现GraphRAG检索
# “请问你们店铺苹果手机都有哪些系列在卖？”--》我们要找出有哪些苹果手机的系列
# 实现步骤：
# 1。LLM->根据用户的问题确定节点的类型以及对应的实体：Trademark:苹果, SPU:
# 2。混合检索-》找出具体的节点信息： {"Trademark":[{"trademark_name":"苹果1"},{"trademark_name":"苹果2"}..]}
# 3。LLM->根据具体节点信息，构建查询语句： MATCH (spu:SPU)-[:Belong]->(tm:Trademark{trademark_name:"苹果"}) RETURN spu
    # NLP2SQL|Text2SQL:自然语言转SQL
# 4。LLM->验证语句的合法性：语法检查、逻辑检查
# 5。LLM->根据第4步反馈的结果，重新构建查询语句
# 6。LLM->执行查询语句，获取结果

import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="jieba") # 忽略jieba库的用户警告，保持日志清洁
import os
import re
import json
import dotenv
import jieba
import logging
import asyncio
from typing import Any, Text
from neo4j import GraphDatabase
from pydantic import BaseModel, Field
from langchain_core.documents import Document
from neo4j.exceptions import CypherSyntaxError
from neo4j_graphrag.retrievers import HybridRetriever

from langchain_openai.chat_models import ChatOpenAI
#from langchain_community.graphs.neo4j_graph import Neo4jGraph
from langchain_neo4j import Neo4jGraph
from neo4j_graphrag.retrievers.text2cypher import extract_cypher
from langchain_community.chains.graph_qa.cypher import CypherQueryCorrector,Schema
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
)
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from langchain_core.embeddings import Embeddings
import search_embedding

load_dotenv()

# 配置控制台日志
logger = logging.getLogger("retrieval")
logger.setLevel(logging.INFO)
if not logger.handlers:
    formatter = logging.Formatter("[%(levelname)s]%(asctime)s: %(message)s")
    handler = logging.StreamHandler() #创建处理器（StreamHandler）：将日志输出到控制台（标准输出 stdout）
    handler.setFormatter(formatter)
    logger.addHandler(handler)


class BgeEmbedding(Embeddings):
    """定义嵌入模型"""
    def __init__(self):
        # 将相对路径转为绝对路径，避免被当作 HuggingFace repo id
        model_path = os.path.join(os.path.dirname(__file__), ".", "model/bge-base-zh-v1.5")
        model_path = os.path.abspath(model_path)
        self.model = SentenceTransformer(model_path)

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        embeddings = self.model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True
        )
        return [list(map(float, emb)) for emb in embeddings]

# 路由输出定义,使用Pydantic定义数据模型
class RouteItem(BaseModel):
    label: str = Field(..., description='节点类型，比如"SKU"、"Attr"') # 节点类型，如"SKU"、"Trademark"、"Attr"
    entity: str = Field(..., description="实体文本")# 实体文本，如 "华为Mate 40"

class RouteOutput(BaseModel):
    outputs: list[RouteItem]
    need_graph_search:bool = Field(..., description="是否需要执行图数据库检索") #走neo4j
    need_local_search:bool = Field(..., description="是否需要执行本地检索") # 走本地RAG
    answer: str | None = Field(None, description="直接回答问题")


class GraphRAG:
    """GraphRAG 知识图谱检索类"""
    def __init__(self):
        self.llm = ChatOpenAI(model_name="gpt-6-luna")
        self.driver = GraphDatabase.driver(os.getenv("NEO4J_URL"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
        self.embedding = BgeEmbedding()
        self.pattern = re.compile(r'[a-zA-Z0-9\u4e00-\u9fa5]+')  # 匹配英文字母、中文字符、数字
        self.local_rag = LocalRAG()

        neo4j_graph = Neo4jGraph(
            os.getenv("NEO4J_URL"),
            os.getenv("NEO4J_USERNAME"),
            os.getenv("NEO4J_PASSWORD"),
            enhanced_schema=True
        )
        self.schema = neo4j_graph.schema

        # 入口节点可选标签
        self.optional_label = (
            '- Category1:   一级分类，如"食品饮料"、"家用电器"、"手机"'
            '- Category2:   二级分类，如"大家电"、"香水彩妆"'
            '- Category3:   三级分类，如"手机"、"香水"、"笔记本"'
            '- Trademark:   品牌，如"华为"、"索芙特"、"金沙河"'
            '- SPU:         商品名称，如"华为Mate 40 pro"'
            '- SKU:         单品名称，如"联想（Lenovo） 拯救者Y9000P 2022 16英寸游戏笔记本电脑 i9-12900H RTX3070Ti 钛晶灰"'
            '- Attr:        商品属性值，如"70英寸"、"蓝色"、"非有机食品"'
            '- User:        用户ID，如"176"'
        )

        self.relationship_rules = """
            - (:User)-[:View]->(:SKU)
            - (:SKU)-[:Belong]->(:SPU)
            - (:SKU)-[:Have]->(:Attr)
            - (:SPU)-[:Belong]->(:Trademark)
            - (:SPU)-[:Belong]->(:Category3)
            - (:Category3)-[:Belong]->(:Category2)
            - (:Category2)-[:Belong]->(:Category1)
    
            必须遵守：
            1. 通过品牌查询商品，只能通过(:SPU)-[:Belong]->(:Trademark)查询，注意，方向不能反了。
            2. 查询属性只能通过(:SKU)-[:Have]->(:Attr)查询。
            3. 禁止生成 (:SPU)-[:Have]->(:Attr)
            4. SKU同时连接SPU和Attr时，这是分支结构，必须拆分多个Match:
                MATCH (:SKU)-[:Have]->(:Attr)
                MATCH (:SKU)-[:Belong]->(:SPU)
            5. 禁止生成 MATCH (:SKU)-[:Belong]->(:SPU)-[:Have]->(:Attr)
            6. 只有用户行为或者个性化问题才使用User节点。
            7. 商品查询等基本查询不使用User节点。
        """

        self.route_label_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    """
                        你是商品知识和中国国家天文台的多轮对话路由助手。
                        你必须始终使用唯一的 RouteOutput 结构返回结果。
                        不要把任何字段值当作工具名称。

                        处理规则：
                        1. 商品知识图谱问题
                         如果问题涉及商品、SKU、SPU、品牌、分类、属性或者用户以及用户的访问历史：
                          - need_graph_search 返回True
                          - need_local_search 返回False
                          - outputs 返回图谱检索入口节点
                          - answer 返回null

                        2. 中国科学院国家天文台的相关内容，走本地知识库检索。
                          - need_local_search 返回True
                          - need_graph_search 返回False
                          - outputs 返回空列表
                          - answer 返回知识库检索结果

                        3. 不需要知识图谱和本地知识的问题
                        例如：
                         - 普通问候
                         - 闲聊
                         - 感谢
                         - 询问前面的聊天内容
                         处理要求：
                         - need_graph_search 返回False
                         - need_local_search 返回False
                         - outputs 返回空列表
                         - 根据问题直接生成 answer

                        可选知识图谱节点：
                        {optional_label}

                        再次强调：
                        无论问题属于哪种情况，都必须返回 RouteOutput
                    """

                ),
                HumanMessagePromptTemplate.from_template("{query}"),
            ]
        )

        # Cypher 生成 prompt
        self.generate_cypher_prompt = ChatPromptTemplate.from_messages([
                SystemMessagePromptTemplate.from_template(
                    """你是一个Cypher专家，请根据入口接口、用户问题和Schema信息，生成准确的Cypher查询语句。
                        {relationship_rules}
                       
                       要求：
                       1. 每个关系的起始标签、关系类型、结束标签，必须按照Schema中的定义填写
                       2. 查询的结果必须直接回答用户的问题
                       3. 不要返回embedding和fulltext等无效属性
                       4. 只需要返回Cypher语句，不需要输出其他无关的内容
                       
                       完整的schema:
                       {schema}
                    """
                ),
                HumanMessagePromptTemplate.from_template("入口节点:\n{entry_nodes}\n\n用户输入:\n{query}\n\nCypher语句: "),
            ])

        self.validate_cypher_prompt = ChatPromptTemplate.from_messages(
            [
                SystemMessagePromptTemplate.from_template(
                    """你是一位Cypher专家，正在审查一位初级开发人员编写的Cypher语句。
                        请根据schema和用户输入，检查以下方面是否存在问题：
                        1. 是否存在语法错误（标签、关系类型、变量、箭头方向）
                        2. 关系方向是否与schema中定义的一致
                        3. 是否漏定义了变量或使用未定义的变量
                        4. 检索出来的内容能否回答用户的问题
                        5. 是否存在无效属性，如embedding、fulltext等
                        6. 仅当用户问题明确涉及用户行为或个性化问题时才需要使用User节点过滤
                        7. 普通商品查询不需要User节点，缺失不算错误。
                        输出要求如下：
                        1. 只输出存在问题的条目，没有问题的检查项则不要做任何输出。
                        2. 以JSON列表格式输出，例如：["错误1", "错误2"]
                        3. 如果完全没有错误，必须输出空列表:[]，不要输出任何解释
                        
                        完整的schema:\n{schema}\n\n                   
                    """
                ),
                HumanMessagePromptTemplate.from_template(
                    "入口节点:\n{entry_nodes}\n\n"
                    "用户输入:\n{query}\n\n"
                    "待验证的Cypher语句:\n{cypher}"
                ),
            ]
        )

        self.correct_cypher_prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(
                """你是一位Cypher专家，正在审核初级开发人员编写的Cypher语句，根据问题重新生成一完整且符合要求的Cypher语句。
                    关系：{relationship_rules}

                   注意：
                   1. 不只是修改箭头方向，还要检查关系两端的节点标签
                   2. 如果原查询把分支错误的写成线性路径，必须拆分成多个Match
                   3. 不要返回embedding和fulltext等无效属性
                   4. 只需要返回Cypher语句，不需要输出其他无关的内容

                   完整的schema:
                   {schema}
                """
            ),
            HumanMessagePromptTemplate.from_template(
                "入口节点:\n{entry_nodes}\n\n"
                "用户输入:\n{query}\n\n"
                "待更正的Cypher语句: \n{cypher}\n\n"
                "错误信息：\n{errors}"
            ),
        ])

    async def route_label(self, query):
        """
        1. 根据用户的问题，确定节点类型及其实体
        :param query:
        :return:
        """
        prompt = self.route_label_prompt.format(
            query=query,
            optional_label=self.optional_label
        )
        #logger.info(f"提示词模版为：{prompt}")
        route_result = self.llm.with_structured_output(RouteOutput).invoke(prompt)
        if not isinstance(route_result, RouteOutput):
            raise ValueError(f"类型返回错误: {type(route_result)}")
        return route_result

    async def node_retrieval(self, route_res, top_k):
        """
        2. 混合检索-》找出具体的节点信息
         outputs=[RouteItem(label='Trademark', entity='苹果'), RouteItem(label='Category3', entity='手机')]
         1.区分节点类型，如果是用户节点则直接检索，其他类型的才需要混合检索
         2.混合检索：向量检索和关键词检索
            retriever = HybridRetriever(
                driver, "vector-index-name", "fulltext-index-name", custom_embedder
            )

            def get_search_results(
                query_text: 关键词,
                query_vector: 向量,
                top_k: int = 5,
                effective_search_ratio: int = 1
            ) -> RawSearchResult:
         3.返回的数据格式：
        {
            “Trademark”:[
                {"trademark_name":“苹果1”, score:1.0},
                {"trademark_name":“小米”, score:0.9}
                {"trademark_name":“华为”, score:0.8}
                {"trademark_name":“联想”, score:0.6},
                {"trademark_name":“Redmi”, score:0.3}
            ],
            “Category3”:[
                {"category_name3":“手机”, score:1.0},
                {"category_name3":“平板”, score:0.9}
                {"category_name3":“电脑”, score:0.8}
                {"category_name3":“硬盘”, score:0.6},
                {"trademark_name":“音箱”, score:0.3}
            ]
        }
        """
        paris = [] # 需要混合检索的节点
        retrieval_nodes = {} # 存储已经检索出来的具体节点
        # 1.先区分节点类型，用户节点需要直接检索
        for node in route_res:
            if node.label == "User":
                # 直接检索
                cypher = "MATCH (n:User) WHERE n.user_id =$user_id RETURN n"
                user_node, _, _ = self.driver.execute_query(cypher, parameters_={"user_id": int(node.entity)})
                if user_node and len(user_node) > 0:
                    retrieval_nodes[node.label] = user_node[0]
            else:
                # 混合检索
                paris.append((node.label, node.entity))

        # 2。再对其他节点进行混合检索
        #[('Trademark', '苹果'), ('Category3', '手机')]
        # 对每个实体生成向量和拆关键词
        nodes, entities = zip(*paris)
        nodes = list(nodes)
        entities = list(entities)

        # 给entities生成向量和关键词
        query_vectors = self.embedding.embed_documents(entities)
        query_texts = [
            " or ".join([word for word in jieba.lcut(text) if self.pattern.fullmatch(word.strip())])
            for text in entities
        ] #"我非常喜欢你" -》 "我 or 非常 or 喜欢 or 你"

        results = []

        # for node, query_vector, query_text in zip(nodes, query_vectors, query_texts):
        #     # 同步检索 -》 异步过程
        #     retriever = HybridRetriever(
        #         self.driver,
        #         f"{node.lower()}_vector",
        #         f"{node.lower()}_fulltext",
        #     )
        #
        #     search_result = retriever.get_search_results(
        #         query_text,
        #         query_vector,
        #         top_k,
        #         effective_search_ratio=2
        #     )
        #     results.append(search_result)

        tasks = []
        for node, query_vector, query_text in zip(nodes, query_vectors, query_texts):
            retriever = HybridRetriever(
                self.driver,
                f"{node.lower()}_vector",
                f"{node.lower()}_fulltext",
            )
            # 异步执行
            tasks.append(
                asyncio.to_thread(
                    retriever.get_search_results,
                    query_text,
                    query_vector,
                    top_k,
                    2
                )
            )
        # 并行执行所有的检索任务
        results = await asyncio.gather(*tasks)

        # 3.将检索结果存储到字典中
        """
            {
                “Trademark”:[
                    {"trademark_name":“苹果1”, score:1.0},
                    {"trademark_name":“小米”, score:0.9}
                    {"trademark_name":“华为”, score:0.8}
                    {"trademark_name":“联想”, score:0.6},
                    {"trademark_name":“Redmi”, score:0.3}
                ],
                “Category3”:[
                    {"category_name3":“手机”, score:1.0},
                    {"category_name3":“平板”, score:0.9}
                    {"category_name3":“电脑”, score:0.8}
                    {"category_name3":“硬盘”, score:0.6},
                    {"trademark_name":“音箱”, score:0.3}
                ],
                “Attr”:[
                    {"attr_value":“蓝色”, score:1.0},
                    {"attr_value":“黑色”, score:1.0},
                    {"attr_value":“红色”, score:1.0}
                ]
            }
            """
        for node, search_result in zip(nodes, results):
            retrieval_nodes.setdefault(node, []).extend([
                {
                    f"{node.lower()}_name": item["node"][f"{node.lower()}_name"],
                    "score": item["score"]
                }
                for item in search_result.records
            ]
            if node !="Attr"
            else [
                {
                    f"{node.lower()}_value": item["node"][f"{node.lower()}_value"],
                    "score": item["score"]
                }
                for item in search_result.records
            ])

        return retrieval_nodes

    async def generate_cypher(self, query, entry_nodes):
        """
        3. 根据具体节点信息，构建查询语句
        :param query:
        :param entry_nodes:
        :return:
        """
        prompt = self.generate_cypher_prompt.format_prompt(
            relationship_rules=self.relationship_rules,
            query=query,
            entry_nodes=entry_nodes,
            schema=self.schema

        )
        llm_output = await self.llm.ainvoke(prompt) #返回模型生成的cypher
        return extract_cypher(llm_output.content) #只返回cypher语句

    async def validate_cypher(self, query, entry_nodes, cypher):
        """
        4. 验证语句的合法性：语法检查、逻辑检查
        :param query:
        :param entry_nodes:
        :param cypher:
        :return:
        """
        errors = []
        try:
            # 1.语法验证
            self.driver.execute_query(f"explain {cypher}")
        except Exception as e:
            errors.append(f"cypher 语法错误：{e}")
            return errors

        # 2.逻辑验证
        prompt = self.validate_cypher_prompt.format_prompt(
            query=query,
            entry_nodes=entry_nodes,
            cypher=cypher,
            schema=self.schema
        )
        llm_output = await self.llm.ainvoke(prompt)
        content = llm_output.content.strip()
        errors.extend(json.loads(content))
        return errors

    async def correct_cypher(self, query, entry_nodes, cypher, errors):
        """
        5. 根据第4步反馈的结果，重新构建查询语句
        :param query:
        :param entry_nodes:
        :param cypher:
        :param errors:
        :return:
        """
        prompt = self.correct_cypher_prompt.format_prompt(
            query=query,
            entry_nodes=entry_nodes,
            cypher=cypher,
            errors=errors,
            schema=self.schema,
            relationship_rules=self.relationship_rules
        )
        llm_output = await self.llm.ainvoke(prompt)
        return extract_cypher(llm_output.content)

    # 针对neo4j进行检索
    async def search_graph(
            self,
            query: Text,
            route_result
    ) -> list[Document]:
        """
        从neo4j中检索问题相关的节点信息
        :param query:  用户问题
        :param route_result:  确定需要检索的节点类型
        :return:
        """
        entry_nodes = await self.node_retrieval(route_result.outputs, top_k=os.getenv("RETRIEVAL_NODE_TOPK"))  # 2. 混合检索-》找出具体的节点信息
        logger.info(f"2. entry_nodes: {entry_nodes}")  # 2. 混合检索-》找出具体的节点信息

        cypher = await self.generate_cypher(query, entry_nodes)  # 3. 根据具体节点信息，构建查询语句
        logger.info(f"3. cypher: {cypher}")

        max_retries = 3  # 纠错最多3次
        for i in range(max_retries + 1):
            try:
                errors = await self.validate_cypher(query, entry_nodes, cypher)  # 4. 验证语句的合法性：语法检查、逻辑检查
                logger.info(f"4. cypher语句验证结果为：{errors}")
            except Exception as e:
                logger.error(f"4. 验证语句的合法性：语法检查、逻辑检查出错：{e}")
                break
            if i >= max_retries:
                logger.warning(f"4. 验证语句的合法性：语法检查、逻辑检查出错超过{max_retries}次，不再纠错")
                break
            if not errors:
                break

            cypher = await self.correct_cypher(query, entry_nodes, cypher, errors)  # 5. 根据第4步反馈的结果，重新构建查询语句
            logger.info(f"5. 根据第4步反馈的结果，重新构建查询语句: {cypher}")

        # 6. 执行查询语句
        docs = [Document(page_content="抱歉，没有找相关的内容！")]
        try:
            result = self.driver.execute_query(cypher)
            if result.records:
                docs = [Document(page_content=str(dict(record))) for record in result.records]
                logger.info(f"6. 执行查询语句结果为：{docs}")

        except Exception as e:
            logger.error(f"6. 执行查询语句出错：{e}")
            return docs

        return docs


    async def search(
        self,
        query: Text,
        user_id: str | None = None,
        chat_events: list[dict[str, Any]] | None = None,
    ) -> list[Document]:
        route_result = await self.route_label(query) # 1. 根据用户的问题，确定节点类型及其实体
        logger.info(f"1. route_result: {route_result}")

        # 根据route_result中need_graph_search和need_local_search判断是走neo4j还是走本地rag检索
        tasks = [] #异步任务列表
        if route_result.need_graph_search:
            # 需要走neo4j
            #docs = await self.search_graph(query, route_result)
            tasks.append(self.search_graph(query, route_result))

        if route_result.need_local_search:
            # 需要走本地rag检索
            #docs = await self.local_rag.search(query)
            tasks.append(self.local_rag.search(query))

        result_groups = await asyncio.gather(*tasks, return_exceptions=True) #return_exceptions=True表示如果任务抛出异常，则将异常作为结果返回,任务之间相互不影响

        docs = []
        if result_groups:
            #遍历输出每个任务的执行结果
            for result in result_groups:
                if isinstance(result, Exception):
                    logger.error(f"检索出错：{result}")
                    continue
                docs.extend(result)
            return docs
        else:
            return [Document(page_content=route_result.answer)]


class LocalRAG:
    async def search(self, query):
        """
        从本地rag中检索问题相关的节点信息
        :param query:  用户问题
        :return:
        """
        results = search_embedding.process(query) #{ "embedding_chunks": chunks }
        """
        ：{'embedding_chunks': [{'chunk_id': 471039124959398456, 'distance': 0.635747492313385, 'entity': {'file_title': 'sample_new.md', 'content': '中国科学院国家天文台是中国科学院直属事业单位，成立于 200
        """
        chunks = results.get("embedding_chunks", [])

        docs = []
        for chunk in chunks:
            content = chunk.get("entity", {}).get("content", "")
            docs.append(Document(page_content=content))

        if docs:
            return docs
        else:
            return [Document(page_content="抱歉，没有找到相关的内容！")]

async def test():
    graph_rag = GraphRAG()
    #query = "我是用户45号，请帮我推荐一下苹果手机都有哪些系列？"
    #query = "你们店铺的苹果手机都有哪些颜色？"
    #query = "请问华为Meta90手机都有哪些颜色？"
    #query = "请推荐一下你们店铺都有哪些苹果系列的手机？"
    query = "苹果手机的运行内容是多少？"
    await graph_rag.search(query)

if __name__ == '__main__':
    asyncio.run(test())