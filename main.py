import numpy as np
import pandas as pd

def get_weights(matrix):
    "Расчет вектора приоритетов и индекса согласованности"
    n = matrix.shape[0]

    #нормализация методом среднего арифметического по столбцам
    col_sums = matrix.sum(axis=0)
    norm_matrix = matrix / col_sums
    weights = norm_matrix.mean(axis=1)

    lambda_max = np.mean(np.dot(matrix, weights) / weights)

    #индекс согласованности
    CI = (lambda_max - n) / (n-1)

    # Таблица случайных индексов
    RI = {1: 0, 2: 0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45}
    RI_value = RI.get(n, 1.45)

    # Отношение согласованности
    CR = CI / RI_value if RI_value != 0 else 0

    return weights, CI, CR

def rank_job(scores, job):
    "Функция генерации весов альтернатив на основе баллов"
    scores_array = np.array(scores)
    weights = scores_array / scores_array.sum()
    return weights

def main():
    try:
        job = [
            'Курьер',
            'Официант',
            'Таксист'
        ]
        n_job = len(job)

        criteria = [
            'Заработная плата',
            'График работы',
            'Близость к дому',
            'Карьерный рост',
            'Рабочий коллектив'
        ]
        n_crit = len(criteria)
        
        print(f"\nАльтернативы: {', '.join(job)}")
        print(f"Критерии: {', '.join(criteria)}")
        print(f"\nКоличество альтернатив: {n_job} (≥3)")
        print(f"Количество критериев: {n_crit} (≥5)")
        
        #Преобразование баллов попарное сравнение (взяли из презентации)
        #равно, безразлично =1
        #немного лучше (хуже) =3 (1/3)
        #лучше (хуже) =5 (1/5)
        #значительно лучше (хуже) =7 (1/7)
        #принципиально лучше (хуже) =9 (1/9)
        #Промежуточные баллы = 2, 4, 6, 8

        # Матрица критериев (экспертные оценки по шкале Саати)
        criteria_matrix = np.array([
            [1, 3, 5, 2, 4],  # Зарплата
            [1 / 3, 1, 3, 1 / 2, 2],  # График
            [1 / 5, 1 / 3, 1, 1 / 4, 1 / 2],  # Близость
            [1 / 2, 2, 4, 1, 3],  # Карьера
            [1 / 4, 1 / 2, 2, 1 / 3, 1]  # Коллектив
        ])

        print("\nМатрица попарных сравнений критериев:")
        print(pd.DataFrame(criteria_matrix, index=criteria, columns=criteria).round(3))

        # Расчет весов критериев
        criteria_weights, CI_crit, CR_crit = get_weights(criteria_matrix)

        print("\nВеса критериев:")
        for i, crit in enumerate(criteria):
            print(f"{crit}: {criteria_weights[i]:.4f}")

        print(f"\nИндекс согласованности (CI): {CI_crit:.4f}")
        print(f"Отношение согласованности (CR): {CR_crit:.4f}")
        if CR_crit < 0.1:
            print("Матрица согласована (CR < 0.1)")
        else:
            print("CR > 0.1 - требуется пересмотреть сравнения")

        # Баллы для каждой вакансии по критериям
        job_data = {
            'Заработная плата': [4, 5, 7],  # Таксист получает больше всех
            'График работы': [8, 6, 5],  # У курьера гибкий график
            'Близость к дому': [7, 8, 6],  # Официант ближе всего
            'Карьерный рост': [3, 4, 2],  # Официант имеет больше перспектив
            'Рабочий коллектив': [6, 7, 5]  # В коллективе официантов лучше
        }

        scores_df = pd.DataFrame(job_data, index=job)
        print("\nОценка вакансий по критериям (шкала 1-10):")
        print(scores_df)

        # Расчет весов альтернатив для каждого критерия
        alt_weight_vectors = []

        for i, crit in enumerate(criteria):
            scores = job_data[crit]
            weights = rank_job(scores, job)
            alt_weight_vectors.append(weights)

            print(f"\nКритерий: {crit}")
            for j, work in enumerate(job):
                print(f"  {work}: балл={scores[j]}, вес={weights[j]:.4f}")

        # Формирование матрицы альтернатив
        alt_matrix = np.column_stack(alt_weight_vectors)

        print("\nМатрица весов альтернатив по критериям:")
        print(pd.DataFrame(alt_matrix, index=job, columns=criteria).round(4))

        # Расчет итоговых оценок
        final_scores = alt_matrix @ criteria_weights

        # Создание DataFrame с результатами
        results_df = pd.DataFrame({
            'Вакансия': job,
            'Итоговый балл': final_scores,
            'Процент': final_scores * 100
        }).sort_values('Итоговый балл', ascending=False)

        results_df['Итоговый балл'] = results_df['Итоговый балл'].round(4)
        results_df['Процент'] = results_df['Процент'].round(1)

        print("\n" + results_df.to_string(index=False))

        best_job = results_df.iloc[0]['Вакансия']
        best_score = results_df.iloc[0]['Итоговый балл']
        print(f"\nИдите работать: '{best_job}'")
        print(f"Итоговая оценка: {best_score:.4f} ({best_score * 100:.1f}%)")

    except ValueError as e:
        print(f"\nОшибка: {e}")
        print("Пожалуйста, проверьте входные данные и попробуйте снова.")
    except Exception as e:
        print(f"\nНепредвиденная ошибка: {e}")

if __name__ == "__main__":
    main()
