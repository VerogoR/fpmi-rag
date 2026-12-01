from rag_core import get_vector_store
from config import TOP_K

TEST_CASES = [
    # 00 — Общая информация о факультете
    {"query": "Сколько студентов, магистрантов и аспирантов учится на ФПМИ?", "expected_file": "00_faculty_overview.md"},
    {"query": "Какие научные подразделения и лаборатории существуют на факультете?", "expected_file": "00_faculty_overview.md"},
    {"query": "Когда был основан факультет прикладной математики и информатики?", "expected_file": "00_faculty_overview.md"},

    # 01 — История факультета
    {"query": "На базе каких кафедр был создан факультет прикладной математики?", "expected_file": "01_history.md"},
    {"query": "Кто был ректором БГУ во время открытия ФПМ и какой приказ оформил его создание?", "expected_file": "01_history.md"},

    # 02 — Руководство
    {"query": "Кто руководил факультетом в период с 1996 по 2019 год?", "expected_file": "02_leadership.md"},
    {"query": "Кто был деканом ФПМИ до Юрия Орловича?", "expected_file": "02_leadership.md"},

    # 03 — Контакты
    {"query": "Какой электронный адрес у приёмной факультета?", "expected_file": "03_contacts.md"},
    {"query": "Как связаться с пресс-службой БГУ?", "expected_file": "03_contacts.md"},

    # 04 — Кафедры
    {"query": "Где находится кафедра технологий программирования и по какому номеру ей позвонить?", "expected_file": "04_departments.md"},
    {"query": "Как связаться с кафедрой теории вероятностей и математической статистики?", "expected_file": "04_departments.md"},

    # 05 — Модель обучения
    {"query": "Как меняется учебный план студентов после второго курса?", "expected_file": "05_education_model.md"},
    {"query": "Какие базовые математические предметы изучают на факультете?", "expected_file": "05_education_model.md"},

    # 06 — Прикладная математика
    {"query": "Какой код специальности Прикладная математика и какую квалификацию получают выпускники?", "expected_file": "06_program_applied_mathematics.md"},
    {"query": "Какие профилизации доступны студентам прикладной математики?", "expected_file": "06_program_applied_mathematics.md"},

    # 07 — Информатика
    {"query": "Как называется квалификация выпускника специальности Информатика?", "expected_file": "07_program_informatics.md"},
    {"query": "Какие профилизации предусмотрены для будущих специалистов по информатике?", "expected_file": "07_program_informatics.md"},

    # 08 — Прикладная информатика
    {"query": "Какой код у специальности Прикладная информатика?", "expected_file": "08_program_applied_informatics.md"},
    {"query": "Какие направления профилизации есть у прикладной информатики?", "expected_file": "08_program_applied_informatics.md"},

    # 09 — Кибербезопасность
    {"query": "Какие дисциплины по выбору изучают на специальности Кибербезопасность?", "expected_file": "09_program_cybersecurity.md"},
    {"query": "Какой код присвоен специальности Кибербезопасность?", "expected_file": "09_program_cybersecurity.md"},

    # 10 — Магистратура
    {"query": "Какие профилизации предлагает магистратура по прикладной математике и информатике?", "expected_file": "10_program_master.md"},
    {"query": "Какой код специальности магистратуры ФПМИ?", "expected_file": "10_program_master.md"},

    # 11 — Поступление
    {"query": "Какие документы необходимо предоставить при поступлении на ФПМИ?", "expected_file": "11_admission.md"},
    {"query": "Какой проходной балл на бюджет по специальности Прикладная информатика в 2025 году?", "expected_file": "11_admission.md"},
    {"query": "Сколько бюджетных и платных мест было на специальности Кибербезопасность в 2025 году?", "expected_file": "11_admission.md"},

    # 12 — Научная деятельность
    {"query": "Сколько научно-исследовательских работ выполнялось за счёт государственного бюджета в 2024 году?", "expected_file": "12_research.md"},
    {"query": "Сколько аспирантов и докторантов обучалось на факультете в 2023 году?", "expected_file": "12_research.md"},
    {"query": "С какими зарубежными странами факультет развивает научное сотрудничество?", "expected_file": "12_research.md"},

    # 13 — Достижения
    {"query": "В какие годы студенты БГУ получали медали на чемпионате мира ICPC?", "expected_file": "13_achievements.md"},
    {"query": "Какие награды завоевывали команды ФПМИ на международных соревнованиях по программированию?", "expected_file": "13_achievements.md"},

    # 16 — Общежитие
    {"query": "По какому адресу расположено общежитие номер 6 БГУ?", "expected_file": "16_hostel.md"},
    {"query": "Какие документы нужны студенту для подачи заявления на общежитие?", "expected_file": "16_hostel.md"},

    # 17 — Студенческое самоуправление
    {"query": "Какие направления деятельности развивает студенческий совет ФПМИ?", "expected_file": "17_student_government.md"},
    {"query": "К кому обратиться за психологической помощью на факультете?", "expected_file": "17_student_government.md"},

    # 18 — Научные школы
    {"query": "Какие научные школы действуют на факультете в области искусственного интеллекта?", "expected_file": "18_scientific_schools.md"},
    {"query": "Кто руководит научной школой по стохастическим дифференциальным уравнениям?", "expected_file": "18_scientific_schools.md"},

    # 19 — Лаборатории
    {"query": "Какие две научно-исследовательские лаборатории относятся непосредственно к ФПМИ?", "expected_file": "19_laboratories.md"},
    {"query": "Какие лаборатории занимаются защитой информации и моделированием физических процессов?", "expected_file": "19_laboratories.md"},

    # 20 — Конференции
    {"query": "Когда проходил международный конгресс по информатике CSIST 2025?", "expected_file": "20_conferences.md"},
    {"query": "Какие научные конференции по теории вероятностей проводились на факультете?", "expected_file": "20_conferences.md"},

    # 21 — Публикации
    {"query": "Сколько научных статей было опубликовано сотрудниками факультета в 2024 году?", "expected_file": "21_publications.md"},
    {"query": "Сколько публикаций за 2023 год вышло в зарубежных изданиях?", "expected_file": "21_publications.md"},

    # 22 — Выпускники и партнёры
    {"query": "Какие известные учёные являются выпускниками ФПМИ?", "expected_file": "22_alumni_partners.md"},
    {"query": "С какими ИТ-компаниями и организациями сотрудничает факультет?", "expected_file": "22_alumni_partners.md"},

    # 23 — Архивные программы
    {"query": "Какие специальности старого каталога образовательных программ больше не реализуются?", "expected_file": "23_archived_programs.md"},
    {"query": "Относится ли специальность Актуарная математика к прекращённым образовательным программам?", "expected_file": "23_archived_programs.md"},

    # 24 — Школьникам и профориентация
    {"query": "Когда был создан ЮНИ-центр-XXI и чем он занимается?", "expected_file": "24_school_outreach_events.md"},
    {"query": "Какие медали получила сборная Беларуси на международном турнире юных математиков?", "expected_file": "24_school_outreach_events.md"},
]

def evaluate_rag():
    print("Запуск оценки качества поиска...")
    vector_store = get_vector_store()

    total_queries = len(TEST_CASES)
    recall_at_1  = 0
    recall_at_3  = 0
    recall_at_5  = 0
    recall_at_10 = 0
    mrr_score  = 0.0

    print(f"{'Вопрос':<40} | {'Правильный файл':<30} | {'Место в топе'}")
    print("-" * 90)

    for case in TEST_CASES:
        query = case["query"]
        expected = case["expected_file"]

        results = vector_store.similarity_search(f"query: {query}", k=10)

        rank = 0
        for i, doc in enumerate(results, 1):
            source = doc.metadata.get("source", "")
            if source == expected:
                rank = i
                break

        if rank == 0:
            print(f"{query[:58]:<60} | {expected:<45} | Не найден")
            mrr_score += 0
        else:
            print(f"{query[:58]:<60} | {expected:<45} | Место {rank}")
            mrr_score += 1.0 / rank

        if 0 < rank <= 1:
            recall_at_1 += 1
        if 0 < rank <= 3:
            recall_at_3 += 1
        if 0 < rank <= 5:
            recall_at_5 += 1
        if 0 < rank <= 10:
            recall_at_10 += 1

    final_recall_1  = recall_at_1  / total_queries
    final_recall_3  = recall_at_3  / total_queries
    final_recall_5  = recall_at_5  / total_queries
    final_recall_10 = recall_at_10 / total_queries
    final_mrr = mrr_score / total_queries

    print("\n" + "="*50)
    print("ИТОГОВЫЕ МЕТРИКИ КАЧЕСТВА ПОИСКА (RAG)")
    print("="*50)
    print(f"Всего тестовых вопросов: {total_queries}")
    print(f"Recall@1 (нашли в топ-1):  {final_recall_1:.2%}")
    print(f"Recall@3 (нашли в топ-3):  {final_recall_3:.2%}")
    print(f"Recall@5 (нашли в топ-5):  {final_recall_5:.2%}")
    print(f"Recall@10 (нашли в топ-10):  {final_recall_10:.2%}")
    print(f"MRR (средний ранг):        {final_mrr:.4f}")
    print("="*50)

if __name__ == "__main__":
    evaluate_rag()
