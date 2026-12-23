from llmlingua import PromptCompressor

MODEL_NAME = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"

print("Загружаем модель...")

compressor = PromptCompressor(
    model_name=MODEL_NAME, use_llmlingua2=True, device_map="cpu"
)

print("Модель успешно загружена!")

text = """
Машинное обучение является одним из направлений
искусственного интеллекта. Оно позволяет компьютерам
обучаться на данных и находить закономерности.
"""

result = compressor.compress_prompt([text], rate=0.5)

print("Исходный текст:", text)
print("Сжатый текст:", result["compressed_prompt"])
