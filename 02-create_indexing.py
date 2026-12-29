import os
import logging
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j_graphrag.indexes import (
    create_vector_index,
    upsert_vectors,
    create_fulltext_index,
)
from sentence_transformers import SentenceTransformer

import jieba
import re


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

embedding_model =  SentenceTransformer("./model/bge-base-zh-v1.5")



def drop_constraint(driver):
    # 删除约束
    records, _, _ = driver.execute_query("show constraints")
    for r in records:
        driver.execute_query(f"drop constraint {r['name']} if exists")


def drop_index(driver):
    # 删除索引
    records, _, _ = driver.execute_query("show index")
    for r in records:
        driver.execute_query(f"drop index {r['name']} if exists")


def vector_indexing(driver, label, property_name):

    try:
        create_vector_index(
            driver=driver,
            name=f"{label.lower()}_vector",
            label=label,
            embedding_property="embedding",
            dimensions=768,
            similarity_fn="cosine",
        )

        records_list = driver.execute_query(f"MATCH (n:{label}) where n.embedding is null RETURN elementId(n) as id, n.{property_name} as text").records

        if not records_list:
            logger.info(f"{label}的{property_name}属性已经存在embedding了")
            return

        record_tuple_list = [(r["id"], r["text"])for r in records_list]
        ids, texts = zip(*record_tuple_list)
        ids = list(ids)
        texts = list(texts)

        vectors = embedding_model.encode(
            texts,
            normalize_embeddings=True
        )

        upsert_vectors(
            driver,
            ids,
            embedding_property="embedding",
            embeddings=vectors
        )



    except Exception as e:
        logger.error(f"给{label}节点添加向量索引失败：{e}")




def fulltext_indexing(driver, label, property_name):

    try:
        create_fulltext_index(
            driver=driver,
            name=f"{label.lower()}_fulltext",
            label=label,
            node_properties=["fulltext"]
        )
        # 生成关键词
        records_list = driver.execute_query(f"MATCH (n:{label}) where n.fulltext is null RETURN elementId(n) as id, n.{property_name} as text").records

        if not records_list:
            logger.info(f"{label}的{property_name}属性已经存在fulltext了")
            return

        record_tuple_list = [(r["id"], r["text"])for r in records_list]

        pattern = re.compile(r'[a-zA-Z0-9\u4e00-\u9fa5]+')

        fulltext_tuple_list = [
            (id, " ".join([word for word in jieba.lcut(text) if pattern.fullmatch(word.strip())]))
            for id, text in record_tuple_list
        ]

        ids, fulltexts = zip(*fulltext_tuple_list)
        ids = list(ids)
        fulltexts = list(fulltexts)

        rows = [
            {
                "id": id,
                "fulltext": fulltexts,
            }
            for id, fulltext in zip(ids, fulltexts)
        ]

        driver.execute_query(
            f"""
                unwind $rows as row
                match (n) where elementId(n) = row.id
                set n.fulltext = row.fulltext
            """,
            parameters_={"rows": rows}
        )

    except Exception as e:
        logger.error(f"给{label}节点添加向量索引失败：{e}")


if __name__=="__main__":


    # 连接配置
    URI = os.getenv("NEO4J_URL")
    AUTH = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))

    # 执行查询
    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        drop_constraint(driver)
        drop_index(driver)
        logger.info("1. 删除约束和索引成功")

        vector_indexing(driver, "SKU", "sku_name")
        vector_indexing(driver, "SPU", "spu_name")
        vector_indexing(driver, "Trademark", "trademark_name")
        vector_indexing(driver, "Category3", "category3_name")
        vector_indexing(driver, "Category2", "category2_name")
        vector_indexing(driver, "Category1", "category1_name")
        vector_indexing(driver, "Attr", "attr_value")


        fulltext_indexing(driver, "SKU", "sku_name")
        fulltext_indexing(driver, "SPU", "spu_name")
        fulltext_indexing(driver, "Trademark", "trademark_name")
        fulltext_indexing(driver, "Category3", "category3_name")
        fulltext_indexing(driver, "Category2", "category2_name")
        fulltext_indexing(driver, "Category1", "category1_name")
        fulltext_indexing(driver, "Attr", "attr_value")
