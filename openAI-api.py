from openai import OpenAI

# -------------------- API 키 설정 ---------------------
# 1. 환경 변수로 설정 후 api_key 생략 가능
# C:\> set OPENAI_API_KEY=your_api_key (Windows)
# python code에서
#import os
#os.environ.get("OPENAI_API_KEY")
#client = OpenAI()
#client = OpenAI(base_url="https://factchat-cloud.mindlogic.ai/v1/gateway")     # 학교에서 제공하는 factchat-cloud.mindlogic.ai/v1/gateway 사용시 base url 지정 필요

# 2. 직접 코드에 입력 가능 (보안상 권장하지 않음)
# API_KEY="xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"

# 3. .env 파일에 OPENAI_API_KEY=your_api_key 형식으로 저장 후 load_dotenv() 사용 가능
# python project root directory에 .env 파일 생성 후 OPENAI_API_KEY=your_api_key 형식으로 저장
# github  사용시에 .gitignore에 .env 추가하여 업로드 방지
#
import os
from dotenv import load_dotenv
load_dotenv()
#openai_api_key = os.environ.get("OPENAI_API_KEY")
#client = OpenAI(api_key=openai_api_key, base_url="https://factchat-cloud.mindlogic.ai/v1/gateway")     # 또는 환경 변수로 설정 후 api_key 생략 가능
os.environ.get("OPENAI_API_KEY")
client = OpenAI(base_url="https://factchat-cloud.mindlogic.ai/v1/gateway")     # 또는 환경 변수로 설정 후 api_key 생략 가능


# ChatGPT 호출
response = client.chat.completions.create(
    # model="gpt-5.5",
    model="claude-fable-5",
    messages=[
    {"role": "system", "content": "You are an expert for neo4j."},
    {"role": "user", "content": "neo4j의 APOC에 대하여 설명해줘"}
    ],
    temperature=0.7,        # 창의성 정도
)

# 응답 출력
print("**********************************\n\n")
print(response.choices[0].message.content)
