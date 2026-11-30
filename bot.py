import asyncio
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import FSInputFile
from rag_core import ask
from config import TELEGRAM_BOT_TOKEN

bot = Bot(token=TELEGRAM_BOT_TOKEN)
dp = Dispatcher()

@dp.message(Command("start"))
async def start(message: types.Message):
    await message.answer(
        '''
Привет! Я ФПМИ Навигатор — неофициальный помощник по факультету прикладной математики и информатики БГУ.
Помогу найти информацию о специальностях, поступлении, учёбе, кафедрах, справках и общежитии.
Например, спроси:
— Чем информатика отличается от прикладной информатики?
— Какие дисциплины изучают на кибербезопасности?
— Где магистранту получить справку?
— Какие были проходные баллы в 2025 году?
В ответах указываю источники и годы данных. Если информации нет или источники расходятся, скажу об этом. Сведения на сайтах могут устаревать — важные условия поступления лучше уточнять в приёмной комиссии.
        '''
    )

@dp.message()
async def handle_question(message: types.Message):
    if not message.text:
        await message.answer("Пожалуйста, отправь текстовый вопрос.")
        return

    await bot.send_chat_action(chat_id=message.chat.id, action="typing")

    try:
        result = await asyncio.to_thread(ask, message.text)

        answer_text = result["answer"]
        images = result.get("local_images", [])

        if images:
            photo_file = FSInputFile(images[0])

            if len(answer_text) <= 1024:
                await message.answer_photo(
                    photo=photo_file,
                    caption=answer_text
                )
            else:
                await message.answer(answer_text)
                await message.answer_photo(
                    photo=photo_file,
                    caption="Фото из базы знаний"
                )
        else:
            await message.answer(answer_text)

    except Exception as e:
        print(f"Ошибка: {e}")
        await message.answer("Произошла ошибка при обработке запроса. Попробуй позже.")

async def main():
    print("Бот запущен и слушает сообщения...")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())
