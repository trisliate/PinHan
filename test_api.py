#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试 Web API"""

import time
import json
import urllib.request
import urllib.error

def test_api():
    """测试 API"""
    url = "http://localhost:8000/convert"
    
    # 等待服务启动
    for i in range(30):
        try:
            data = json.dumps({
                "pinyin": "nihao",
                "top_k": 3
            }).encode('utf-8')
            
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"}
            )
            
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read())
                print(json.dumps(result, indent=2, ensure_ascii=False))
                return
        except urllib.error.URLError:
            if i < 29:
                print(f"等待服务启动... {i+1}/30")
                time.sleep(1)
            else:
                print("错误：服务未启动")
                return

if __name__ == "__main__":
    test_api()
