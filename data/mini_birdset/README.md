# Мини-набор BirdSet для живой проверки UI

32 клипа из публичного BirdSet `test_5s`: по 4 размеченных клипа из каждого
из восьми поднаборов (HSN, NBP, NES, PER, POW, SNE, SSW, UHH). Набор нужен
для кнопки «Проверить на 32 тестовых клипах BirdSet» в интерфейсе.

- `manifest.csv` — `split`, `id`, `labels` (JSON-список видов), `audio_file`,
  `license`, `source`;
- `audio/<SPLIT>/<id>.wav` — моно-аудио 32 кГц.

Клипы получены из официального публичного зеркала BirdSet:
`https://storage.googleapis.com/esp-data-274503/birdset/v0.1.0/raw/`.
Тестовые поднаборы BirdSet распространяются под CC BY 4.0, POW — под CC0 1.0;
метаданные конкретного клипа (включая источник) сохранены в `manifest.csv`.
BirdSet: <https://huggingface.co/datasets/DBD-research-group/BirdSet>.

Набор не является репрезентативной выборкой для оценки качества: это
быстрая проверка и пример работы интерфейса. Основная выборка
(2 849 клипов) описана в `artifacts/birdset_eval_manifest.csv`.
