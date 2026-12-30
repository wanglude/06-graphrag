"""
GraphRAG 知识图谱检索 FastAPI 服务
根据前端页面适配：
- 接口路径: /stream_response?query=...
- 响应格式: 裸文本流（前端直接拼接 chunk，无需 SSE data: 包装）
- 支持 Markdown 渲染（前端使用 marked.js 解析）
"""
import uvicorn
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.prompts import ChatPromptTemplate,SystemMessagePromptTemplate, HumanMessagePromptTemplate

from graphrag_retrieval import GraphRAG

app = FastAPI(title="知识库检索服务", version="1.0.0")
app.mount("/static", StaticFiles(directory="templates"), name="static")
graphrag = GraphRAG()

answer_prompt = ChatPromptTemplate.from_messages([
    SystemMessagePromptTemplate.from_template(
        "你是一个专业的推荐助手。\n"
        "根据用户的问题从知识图谱和本地知识库中检索数据，用清晰、自然的语言进行回答。\n"
        "要求：\n"
        "- 从知识图谱中提取关键商品信息（商品名、品牌、分类、属性等）\n"
        "- 从本地知识库中提取中国科学院国家天文台相关的信息"
        "- 以 Markdown 格式输出，适当使用列表、加粗等排版\n"
        "- 语气亲切自然，像专业的客服人员一样回复\n"
        "- 若检索结果为空或无关，如实告知用户\n"
        ),
        HumanMessagePromptTemplate.from_template(
            "用户问题：{query}\n\n"
            "检索结果：\n{context}\n\n"
            "请根据以上信息回答用户问题："
            ),
    ])


@app.get("/")
async def homepage():
    """返回前端聊天页面"""
    return FileResponse("templates/naive_index.html")


@app.get("/stream_response")
async def stream_response(query: str = Query(..., description="用户查询文本")):
    async def text_stream():
        try:
            # 2. GraphRAG 检索
            docs = await graphrag.search(query=query)
            # 3. 拼接检索结果作为 context
            raw_parts = [doc.page_content for doc in docs if doc.page_content]
            if raw_parts:
                context = "\n".join(raw_parts)
            else:
                context = "（未检索到相关数据）"

            # 4. 构建 LLM prompt
            prompt = answer_prompt.format_prompt(query=query, context=context)
            full_answer = ""
            async for chunk in graphrag.llm.astream(prompt.to_messages()):
                token = chunk.content or ""
                if not token:
                    continue
                full_answer += token
                yield token


        except Exception as e:
            yield f"（检索失败）{e}"

    return StreamingResponse(text_stream(), media_type="text/plain")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8089)