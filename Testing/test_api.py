import requests
import json

# 这是你未来手机 App 会呼叫的网址（目前架设在你的本机）
url = 'http://127.0.0.1:8000/predict'

# 拿一张你刚才爬虫抓下来的照片来测试
image_path = '../my_malaysia_food/nasi_lemak/nasi_lemak_000.jpg'

print(f"📱 正在模拟手机 App...\n正在传送图片: {image_path} 给后端 API...")

try:
    # 模拟手机打包图片并通过网络发送的过程
    with open(image_path, 'rb') as file:
        files = {'file': file}
        response = requests.post(url, files=files)
        
    print("\n✅ 叮！后端 API 成功回传！手机 App 接收到的纯数据如下：")
    # 打印排版好的 JSON 格式
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))

except requests.exceptions.ConnectionError:
    print("\n❌ 错误：无法连接到 API。")
    print("💡 提示：你必须先打开另一个终端机 (Terminal)，启动 FastAPI 服务器：")
    print("   👉 python3 -m uvicorn api:app --reload")
except FileNotFoundError:
    print(f"\n❌ 错误：找不到图片 {image_path}，请修改成你电脑里真实存在的图片路径！")
