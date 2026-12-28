import os
import logging
from dotenv import load_dotenv
from neo4j import GraphDatabase

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()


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



if __name__=="__main__":


    # 连接配置
    URI = os.getenv("NEO4J_URL")
    AUTH = (os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD"))

    # 执行查询
    with GraphDatabase.driver(URI, auth=AUTH) as driver:
        drop_constraint(driver)
        drop_index(driver)
        logger.info("1. 删除约束和索引成功")
