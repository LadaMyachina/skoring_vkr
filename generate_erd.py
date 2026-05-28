"""Generate ER diagram for credit_applications table as standalone HTML."""

html_content = """<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>ER-диаграмма — credit_applications</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: #f0f2f5;
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            padding: 40px 20px;
        }
        .diagram-title {
            font-size: 22px;
            font-weight: 700;
            text-align: center;
            margin-bottom: 24px;
            color: #1a1a2e;
        }
        .wrapper {
            display: flex;
            flex-direction: column;
            align-items: center;
        }
        .table-container {
            background: #ffffff;
            border-radius: 12px;
            box-shadow: 0 4px 24px rgba(0,0,0,0.10);
            overflow: hidden;
            min-width: 520px;
        }
        .table-header {
            background: linear-gradient(135deg, #1a1a2e, #16213e);
            color: #ffffff;
            padding: 14px 24px;
            font-size: 18px;
            font-weight: 600;
            letter-spacing: 0.5px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .table-header .icon {
            font-size: 20px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
        }
        thead th {
            background: #e8ecf1;
            color: #333;
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            padding: 10px 16px;
            text-align: left;
            border-bottom: 2px solid #d0d5dd;
        }
        tbody td {
            padding: 10px 16px;
            font-size: 14px;
            color: #333;
            border-bottom: 1px solid #eef0f3;
        }
        tbody tr:last-child td { border-bottom: none; }
        tbody tr:hover { background: #f7f9fc; }
        .pk { color: #e67e22; font-weight: 700; }
        .idx { color: #2980b9; font-weight: 600; }
        .nn { color: #27ae60; }
        .nullable { color: #95a5a6; }
        .type {
            font-family: 'Consolas', 'Courier New', monospace;
            background: #f0f2f5;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 13px;
            white-space: nowrap;
        }
        .constraints {
            font-size: 12px;
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
        }
        .badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.3px;
        }
        .badge-pk { background: #fef3e2; color: #e67e22; border: 1px solid #f5cba7; }
        .badge-index { background: #d6eaf8; color: #2471a3; border: 1px solid #aed6f1; }
        .badge-notnull { background: #d5f5e3; color: #1e8449; border: 1px solid #abebc6; }
        .badge-null { background: #f2f3f4; color: #7f8c8d; border: 1px solid #d5d8dc; }
        .legend {
            margin-top: 20px;
            display: flex;
            gap: 16px;
            flex-wrap: wrap;
            justify-content: center;
        }
        .legend-item {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 13px;
            color: #555;
        }
        .footer-note {
            margin-top: 16px;
            font-size: 12px;
            color: #999;
            text-align: center;
        }
    </style>
</head>
<body>
    <div class="wrapper">
        <div class="diagram-title">ER-диаграмма базы данных</div>
        <div class="table-container">
            <div class="table-header">
                <span class="icon">&#9638;</span> credit_applications
            </div>
            <table>
                <thead>
                    <tr>
                        <th style="width:28%">Атрибут</th>
                        <th style="width:22%">Тип</th>
                        <th style="width:22%">Ограничения</th>
                        <th style="width:28%">Описание</th>
                    </tr>
                </thead>
                <tbody>
                    <tr>
                        <td class="pk">id</td>
                        <td><span class="type">INTEGER</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-pk">PK</span>
                                <span class="badge badge-notnull">AUTO INCR</span>
                            </div>
                        </td>
                        <td>Уникальный идентификатор заявки</td>
                    </tr>
                    <tr>
                        <td class="idx">client_data</td>
                        <td><span class="type">JSON</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-notnull">NOT NULL</span>
                            </div>
                        </td>
                        <td>Входные признаки заёмщика</td>
                    </tr>
                    <tr>
                        <td>prediction_result</td>
                        <td><span class="type">FLOAT</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-notnull">NOT NULL</span>
                            </div>
                        </td>
                        <td>Вероятность дефолта (0–1)</td>
                    </tr>
                    <tr>
                        <td class="idx">risk_level</td>
                        <td><span class="type">VARCHAR(20)</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-notnull">NOT NULL</span>
                                <span class="badge badge-index">INDEX</span>
                            </div>
                        </td>
                        <td>Уровень риска (high / medium / low)</td>
                    </tr>
                    <tr>
                        <td class="idx">credit_decision</td>
                        <td><span class="type">VARCHAR(20)</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-notnull">NOT NULL</span>
                                <span class="badge badge-index">INDEX</span>
                            </div>
                        </td>
                        <td>Решение (approved / rejected)</td>
                    </tr>
                    <tr>
                        <td class="idx">timestamp</td>
                        <td><span class="type">DATETIME</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-notnull">NOT NULL</span>
                                <span class="badge badge-index">INDEX</span>
                            </div>
                        </td>
                        <td>Дата и время создания</td>
                    </tr>
                    <tr>
                        <td>model_version</td>
                        <td><span class="type">VARCHAR(50)</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-notnull">NOT NULL</span>
                            </div>
                        </td>
                        <td>Версия ML-модели</td>
                    </tr>
                    <tr>
                        <td>feature_importance</td>
                        <td><span class="type">JSON</span></td>
                        <td>
                            <div class="constraints">
                                <span class="badge badge-null">NULL</span>
                            </div>
                        </td>
                        <td>SHAP-значения признаков</td>
                    </tr>
                </tbody>
            </table>
        </div>
        <div class="legend">
            <div class="legend-item"><span class="badge badge-pk">PK</span> Первичный ключ</div>
            <div class="legend-item"><span class="badge badge-index">INDEX</span> Индекс</div>
            <div class="legend-item"><span class="badge badge-notnull">NOT NULL</span> Обязательное поле</div>
            <div class="legend-item"><span class="badge badge-null">NULL</span> Допускает NULL</div>
        </div>
        <div class="footer-note">SQLite / SQLAlchemy 2.0 ORM — credit_risk.db</div>
    </div>
</body>
</html>
"""

with open("C:\\vkr\\erd_diagram.html", "w", encoding="utf-8") as f:
    f.write(html_content)

print("ER diagram saved to C:\\vkr\\erd_diagram.html")
