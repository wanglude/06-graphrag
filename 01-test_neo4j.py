from neo4j import GraphDatabase

# 连接配置
URI = "neo4j://localhost:7687"
AUTH = ("neo4j", "12345678")

# 执行查询
with GraphDatabase.driver(URI, auth=AUTH) as driver:
 # 查询某个导演在某个年份之后拍过的电影
    records, _, _ = driver.execute_query(
    """
        MATCH(n:SPU)-[:Belong]->(:Trademark{trademark_name:$tm_name}) RETURN n.spu_name as spu_name
    """,
    parameters_={"tm_name": "苹果"},
    database_="neo4j"
    )

    # 处理结果
    print(f"查询返回了 {len(records)} 条记录")
    print(records)
    for record in records:
        print(f"{record['spu_name']}")