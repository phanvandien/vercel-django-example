from django.urls import path
from .views import OcrGeminiAPIView

urlpatterns = [
    path('', OcrGeminiAPIView.as_view(), name='ocr-gemini-api'),
]