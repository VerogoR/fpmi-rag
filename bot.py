import asyncio
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from rag_core import ask
from config import TELEGRAM_BOT_TOKEN

bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()

@dp.message(Command("start"))
async def start(message: types.Message):
    await message.answer(
        "Привет! Я RAG-помощник. Задай мне вопрос по загруженным документам."
    )

@dp.message()
async def handle_question(message: types.Message):
    if not message.text:
        await message.answer("Пожалуйста, отправь текстовый вопрос.")
        return

    await bot.send_chat_action(chat_id=message.chat.id, action="typing")

    try:
        answer = await asyncio.to_thread(ask, message.text)
        await message.answer(answer)
    except Exception as e:
        print(f"Ошибка: {e}")
        await message.answer("Произошла ошибка при обработке запроса. Попробуй позже.")

async def main():
    print("Бот запущен и слушает сообщения...")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
