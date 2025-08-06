import base64
import io
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status
from rest_framework.parsers import MultiPartParser, FormParser
from .serializers import ImageUploadSerializer
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from google.api_core.exceptions import ResourceExhausted
from pydantic import BaseModel, Field, ValidationError
from typing import List
import json
import time
from PIL import Image
from django.shortcuts import render

# ---------- CẤU HÌNH ----------
GOOGLE_API_KEY = "AIzaSyCKqZYD2hVI_uSgc90Uax5zGRKNCO9TcqI"
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY
)

# ---------- MODEL DỮ LIỆU ----------
class Attribute(BaseModel):
    Sbd: str = Field(..., description="Số báo danh")
    Thi: float = Field(..., description="Điểm thi")

class Table(BaseModel):
    items: List[Attribute]

# ---------- PROMPT ----------
prompt_text = """
Trích xuất danh sách sinh viên từ ảnh bảng điểm bên dưới.

Đối với cột "Sbd", hãy trích xuất tất cả các chữ số, bao gồm cả số 0 phía trước (nếu có).
Đối với cột điểm "Thi":
- Nếu giá trị là số nguyên như "80" hoặc "75", hãy định dạng lại thành "8.0" hoặc "7.5".
- Nếu không có chữ số hoặc không thể chuyển đổi thành số, hãy trả kết quả bằng "0.0".
- Đảm bảo điểm Thi là một số thập phân (float).

Trả về kết quả theo định dạng JSON như sau:

```json
{
  "items": [
    { "Sbd": "00123", "Thi": 8.5 },
    { "Sbd": "00456", "Thi": 7.0 }
  ]
}
"""

# ---------- HÀM XỬ LÝ ----------
def extract_data_from_base64(image_base64, max_retries=3, initial_delay=2):
    try:
        image_bytes = base64.b64decode(image_base64)
        image = Image.open(io.BytesIO(image_bytes))

        mime_type = "jpeg" if image.format.lower() in ["jpeg", "jpg"] else "png"
        data_uri = f"data:image/{mime_type};base64,{image_base64}"

        message = HumanMessage(content=[
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": data_uri}}
        ])

        for attempt in range(max_retries):
            try:
                result = llm.invoke([message])
                raw = result.content.strip()

                if raw.startswith("```json"):
                    raw = raw[len("```json"):].strip()
                if raw.endswith("```"):
                    raw = raw[:-3].strip()

                parsed = json.loads(raw)
                validated = Table.model_validate(parsed)
                return validated.model_dump()

            except (json.JSONDecodeError, ValidationError) as parse_err:
                return {"error": "Lỗi định dạng phản hồi Gemini", "details": str(parse_err)}
            except ResourceExhausted:
                if attempt < max_retries - 1:
                    time.sleep(initial_delay * (2 ** attempt))
                else:
                    return {"error": "Quota vượt quá, không thể gọi Gemini"}
    except Exception as e:
        return {"error": f"Lỗi xử lý ảnh: {str(e)}"}

# ---------- VIEW CLASS-BASED ----------
class OcrGeminiAPIView(APIView):
    parser_classes = [MultiPartParser, FormParser]

    def get(self, request, *args, **kwargs):
        # Hiển thị giao diện upload khi truy cập /api/ocr/
        return render(request, 'api/index.html')

    def post(self, request, format=None):
        serializer = ImageUploadSerializer(data=request.data)
        if serializer.is_valid():
            image_file = serializer.validated_data['image']
            image_bytes = image_file.read()
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')
            result = extract_data_from_base64(image_base64)
            return Response({"result": result}, status=status.HTTP_200_OK)
        return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)