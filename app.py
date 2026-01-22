import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from dotenv import load_dotenv
import httpx

# 加载环境变量
load_dotenv()

app = FastAPI(title="Digital Twin Chat API", version="1.0.0")

# 配置 CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # 在生产环境中应该限制为特定域名
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件目录
app.mount("/static", StaticFiles(directory="static"), name="static")

# API 配置
API_BASE_URL = "https://space.ai-builders.com/backend"
MODEL_NAME = "gpt-5"


class ChatRequest(BaseModel):
    message: str


class ChatResponse(BaseModel):
    response: str


@app.get("/")
async def root():
    """返回前端页面"""
    return FileResponse("static/index.html")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    聊天端点：接收用户消息，转发给 GPT-5 模型，返回回复
    """
    # 从环境变量获取 token
    token = os.getenv("AI_BUILDER_TOKEN")
    if not token:
        raise HTTPException(
            status_code=500,
            detail="AI_BUILDER_TOKEN not found in environment variables"
        )
    
    # 准备请求头
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    
    # 准备请求体（OpenAI 兼容格式）
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": request.message
            }
        ],
        "temperature": 1.0,  # GPT-5 只支持 temperature=1.0
        "max_completion_tokens": 2000  # GPT-5 使用 max_completion_tokens
    }
    
    try:
        # 调用 AI Builder API
        # 使用 follow_redirects=True 自动跟随重定向
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=True) as client:
            url = f"{API_BASE_URL}/v1/chat/completions"
            
            # 发送 POST 请求
            response = await client.post(
                url,
                headers=headers,
                json=payload,
                follow_redirects=True
            )
            
            # 检查响应状态
            if response.status_code != 200:
                error_detail = response.text[:500] if response.text else "No error message"
                raise HTTPException(
                    status_code=response.status_code,
                    detail=f"AI Builder API error ({response.status_code}): {error_detail}"
                )
            
            # 解析响应
            data = response.json()
            
            # 提取回复内容
            if "choices" in data and len(data["choices"]) > 0:
                reply = data["choices"][0]["message"]["content"]
                return ChatResponse(response=reply)
            else:
                raise HTTPException(
                    status_code=500,
                    detail="Invalid response format from AI Builder API"
                )
                
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Request timeout: AI Builder API took too long to respond"
        )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to connect to AI Builder API: {str(e)}"
        )
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
